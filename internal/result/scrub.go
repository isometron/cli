package result

import (
	"os"
	"os/user"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// Scrub replaces every occurrence of the home directory in s with "~".
// An empty home or "/" leaves s unchanged (replacing "/" would mangle every path).
func Scrub(s, home string) string {
	if home == "" {
		return s
	}
	home = filepath.Clean(home)
	if home == "/" || home == "." {
		return s
	}
	return strings.ReplaceAll(s, home, "~")
}

// Scrubber removes personal details from text written into a result file:
// each home folder becomes "~", then each username that is a whole path
// segment elsewhere (/mnt/<name>/…, /media/<name>) becomes "<user>".
type Scrubber struct {
	Homes []string
	Users []string
}

// commonFolderNames are never treated as usernames: replacing them would
// mangle ordinary paths such as /usr/lib or /usr/share.
var commonFolderNames = []string{
	"bin", "boot", "dev", "etc", "home", "lib", "lib64", "local", "media", "mnt", "opt",
	"proc", "root", "run", "sbin", "share", "snap", "src", "srv", "sys", "tmp", "usr", "var",
	"Applications", "Library", "System", "Users", "Volumes",
}

// Scrub applies the scrubber to s.
func (sc Scrubber) Scrub(s string) string {
	homes := slices.Clone(sc.Homes)
	// Longest first, so /home/pi/x isn't partly replaced by a shorter home.
	slices.SortFunc(homes, func(a, b string) int { return len(b) - len(a) })
	for _, h := range homes {
		s = Scrub(s, h)
	}
	for _, u := range sc.Users {
		if u == "" || slices.Contains(commonFolderNames, u) || strings.ContainsAny(u, "/\x00") {
			continue
		}
		re := regexp.MustCompile(`/` + regexp.QuoteMeta(u) + `([^A-Za-z0-9._-]|$)`)
		// Repeat, since a match consumes the "/" that starts the next segment.
		for {
			next := re.ReplaceAllString(s, "/<user>$1")
			if next == s {
				break
			}
			s = next
		}
	}
	return s
}

// CurrentScrubber is the scrubber for this process: the user's home and name,
// and under sudo also the invoking user's (SUDO_USER), whose paths a run
// started with sudo still uses.
func CurrentScrubber() Scrubber {
	var sc Scrubber
	if h, err := os.UserHomeDir(); err == nil {
		sc.Homes = append(sc.Homes, h)
	}
	if u, err := user.Current(); err == nil {
		sc.Users = append(sc.Users, u.Username)
		if u.HomeDir != "" && !slices.Contains(sc.Homes, u.HomeDir) {
			sc.Homes = append(sc.Homes, u.HomeDir)
		}
	}
	if name := os.Getenv("SUDO_USER"); name != "" {
		sc.Users = append(sc.Users, name)
		if u, err := user.Lookup(name); err == nil && u.HomeDir != "" {
			sc.Homes = append(sc.Homes, u.HomeDir)
		}
	}
	return sc
}
