package result

import (
	"os"
	"os/user"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// After a home folder, only a letter or digit continues the name (/home/pi vs
// /home/pilot); anything else, even ".", "-" or "_", still scrubs it, so the
// home is never left in "/home/pi." or "/home/pi-old" (privacy first).
const homeEnd = `([^A-Za-z0-9]|$)`

// A username elsewhere is replaced only as a whole folder name, so ordinary
// names that merely contain it (/x/dylans, /x/my-dylan) are left alone.
const userEnd = `([^A-Za-z0-9._-]|$)`

// replaceSegment replaces every occurrence of path in s (ignoring case) that
// is followed by end, with repl, keeping the character that follows it.
func replaceSegment(s, path, end, repl string) string {
	re := regexp.MustCompile(`(?i)` + regexp.QuoteMeta(path) + end)
	// Repeat, since a match consumes the "/" that may start the next one.
	for {
		next := re.ReplaceAllString(s, strings.ReplaceAll(repl, "$", "$$")+"${1}")
		if next == s {
			return s
		}
		s = next
	}
}

// Scrub replaces the home directory in s with "~" wherever it is a whole path
// segment, ignoring case: /home/pi/x becomes ~/x, but /home/pilot stays as it
// is. An empty home or "/" leaves s unchanged (replacing "/" would mangle every
// path).
func Scrub(s, home string) string {
	if home == "" {
		return s
	}
	home = filepath.Clean(home)
	if home == "/" || home == "." {
		return s
	}
	return replaceSegment(s, home, homeEnd, "~")
}

// Scrubber removes personal details from text written into a result file:
// each home folder becomes "~", then each username that is a whole path
// segment elsewhere (/mnt/<name>/…, /media/<name>) becomes "<user>". Matching
// ignores case: macOS disks do, and scrubbing a little too much is harmless.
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
	// Generic logins on build machines and cloud images: their names also appear
	// in ordinary paths (llama.cpp/build/bin), and aren't personal.
	"build", "models", "cuda", "nvidia", "ubuntu", "admin", "user", "runner", "ec2-user", "workspace",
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
		if u == "" || isCommonFolderName(u) || strings.ContainsAny(u, "/\x00") {
			continue
		}
		s = replaceSegment(s, "/"+u, userEnd, "/<user>")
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

func isCommonFolderName(name string) bool {
	return slices.ContainsFunc(commonFolderNames, func(c string) bool { return strings.EqualFold(c, name) })
}
