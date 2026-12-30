package result

import (
	"bytes"
	"encoding/json"
	"os"
	"os/user"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/isometron/cli/internal/bench"
	"github.com/isometron/cli/internal/hw"
	"github.com/isometron/cli/internal/sensors"
	"github.com/isometron/cli/internal/spec"
)

var (
	m4 = hw.Machine{OSFamily: "darwin", OS: "macOS", OSVersion: "26.6.2", CPU: "Apple M4", AppleChip: "Apple M4", RAMBytes: 17179869184}
	pi = hw.Machine{OSFamily: "linux", OS: "Debian GNU/Linux", OSVersion: "12", Kernel: "6.6.51+rpt-rpi-2712", CPU: "Raspberry Pi 5 Model B Rev 1.0", Board: "Raspberry Pi 5 Model B Rev 1.0", RAMBytes: 8589934592}

	build   = bench.Build{Version: "1.1.1-dev", Number: 13041, Commit: "56354d960"}
	measure = time.Date(2026, 12, 6, 20, 1, 2, 0, time.UTC)
)

func metric(samples ...float64) *bench.Metric {
	m := bench.NewMetric(samples)
	return &m
}

func okDepth(depth int, tg *bench.Metric) bench.DepthResult {
	return bench.DepthResult{Depth: depth, Status: "ok", PP: metric(300, 301, 302, 303, 304), TG: tg}
}

func metalObserved() *bench.Observed {
	return &bench.Observed{Backend: "Metal", LayersOffloaded: 37, LayersTotal: 37, FlashAttention: true, TypeK: "f16", TypeV: "f16", Batch: 2048, UBatch: 512, Threads: 4, SplitMode: "layer"}
}

func qwen4b(t *testing.T) spec.Model {
	t.Helper()
	m, ok := spec.ByID("qwen3-4b")
	if !ok {
		t.Fatal("qwen3-4b missing from spec")
	}
	return m
}

func TestCPUFallbackFlag(t *testing.T) {
	stable := []bench.DepthResult{okDepth(0, metric(36, 36, 36, 36, 36))}
	cpuBackend := metalObserved()
	cpuBackend.Backend = "CPU"
	partial := metalObserved()
	partial.LayersOffloaded = 20

	tests := []struct {
		name    string
		machine hw.Machine
		obs     *bench.Observed
		want    bool
	}{
		{"metal, all layers", m4, metalObserved(), false},
		{"apple chip but CPU backend", m4, cpuBackend, true},
		{"apple chip, partial offload", m4, partial, true},
		{"nvidia GPU but CPU backend", hw.Machine{GPUs: []hw.GPU{{Name: "NVIDIA GeForce RTX 4090", MemoryBytes: 25757220864}}}, cpuBackend, true},
		{"no GPU, CPU backend (Pi)", pi, &bench.Observed{Backend: "CPU", LayersTotal: 37}, false},
		{"nothing ran", m4, nil, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			flags, _ := Checks(tt.machine, tt.obs, stable)
			if got := len(flags) == 1 && flags[0] == "cpu_fallback"; got != tt.want {
				t.Errorf("flags = %v, want cpu_fallback: %v", flags, tt.want)
			}
		})
	}
}

func TestUnstableWarning(t *testing.T) {
	_, warnings := Checks(m4, metalObserved(), []bench.DepthResult{okDepth(0, metric(10, 10, 10, 10, 13))})
	if len(warnings) != 1 || warnings[0] != "unstable" {
		t.Errorf("warnings = %v, want [unstable]", warnings)
	}
	_, warnings = Checks(m4, metalObserved(), []bench.DepthResult{
		okDepth(0, metric(10, 10.1, 9.9, 10, 10)),
		{Depth: 8192, Status: "did_not_fit", Reason: "out of memory"},
	})
	if len(warnings) != 0 {
		t.Errorf("warnings = %v, want none", warnings)
	}
}

func TestScrubHomeInRawLog(t *testing.T) {
	if got := Scrub("/Users/dylan/x.gguf failed", "/Users/dylan"); got != "~/x.gguf failed" {
		t.Errorf("Scrub = %q", got)
	}
	if got := Scrub("/Users/dylan/x.gguf", "/Users/dylan/"); got != "~/x.gguf" {
		t.Errorf("Scrub with trailing slash = %q", got)
	}
	for _, home := range []string{"", "/"} {
		if got := Scrub("/a/b", home); got != "/a/b" {
			t.Errorf("Scrub(home=%q) = %q, want unchanged", home, got)
		}
	}

	home := "/Users/dylan"
	results := []bench.DepthResult{
		okDepth(0, metric(36, 36, 36, 36, 36)),
		{Depth: 8192, Status: "error", Reason: "failed to load " + home + "/models/x.gguf"},
	}
	model := qwen4b(t)
	model.GGUF.File = home + "/models/" + model.GGUF.File
	r := New(m4, model, build, metalObserved(), results, "=== llama-bench -m "+home+"/x.gguf\nerror at "+home+"/y", Scrubber{Homes: []string{home}}, measure)
	b, _ := json.Marshal(r)
	if strings.Contains(string(b), home) {
		t.Errorf("result still contains the home directory:\n%s", b)
	}
	if !strings.Contains(r.RawLog, "-m ~/x.gguf") || !strings.Contains(r.Results[1].Reason, "~/models/x.gguf") || !strings.HasPrefix(r.Model.File, "~/") {
		t.Errorf("home not replaced with ~: raw_log=%q reason=%q file=%q", r.RawLog, r.Results[1].Reason, r.Model.File)
	}
}

func TestNoHostnameOrUser(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home directory")
	}
	u, err := user.Current()
	if err != nil {
		t.Skip("no current user")
	}
	raw := "=== llama-bench -m " + filepath.Join(home, "models", "x.gguf") + "\nload_tensors: offloaded 37/37 layers to GPU\n" +
		"llama_model_load: /Volumes/T7/" + u.Username + "/models/x.gguf\n"
	r := New(m4, qwen4b(t), build, metalObserved(), []bench.DepthResult{okDepth(0, metric(36, 36, 36, 36, 36))}, raw, CurrentScrubber(), measure)
	b, _ := json.Marshal(r)

	var identifying []string
	if h, err := os.Hostname(); err == nil {
		identifying = append(identifying, h)
	}
	// A generic login (runner on CI, ubuntu on cloud images) isn't personal and is
	// deliberately left in other paths, so only a real name is searched for.
	if u, err := user.Current(); err == nil && !isCommonFolderName(u.Username) {
		identifying = append(identifying, u.Username)
	}
	for _, s := range identifying {
		if len(s) < 3 {
			continue // too short to search for without false matches
		}
		if strings.Contains(string(b), s) {
			t.Errorf("result contains %q", s)
		}
	}
}

func TestWriteFileName(t *testing.T) {
	r := New(m4, qwen4b(t), build, metalObserved(), []bench.DepthResult{okDepth(0, metric(36, 36, 36, 36, 36))}, "", Scrubber{Homes: []string{"/Users/dylan"}}, measure)
	dir := filepath.Join(t.TempDir(), "isometron-results")
	path, err := Write(r, dir)
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(dir, "20261206-200102_qwen3-4b.json"); path != want {
		t.Errorf("path = %q, want %q", path, want)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var back Result
	if err := json.Unmarshal(b, &back); err != nil {
		t.Fatalf("written file is not valid JSON: %v", err)
	}
	if back.MeasuredAt != "2026-12-06T20:01:02Z" {
		t.Errorf("measured_at = %q", back.MeasuredAt)
	}
}

// goldenFiles are result files covering every shape the schema allows: all
// depths measured (with memory and sensor readings), attempted and
// predicted "did not fit", an error, nothing ran, settings not recorded, and
// the sustained test.
func goldenFiles(t *testing.T) map[string]any {
	t.Helper()
	okJSON, err := os.ReadFile("../bench/testdata/ok.json")
	if err != nil {
		t.Fatal(err)
	}
	okLog, err := os.ReadFile("../bench/testdata/ok.log")
	if err != nil {
		t.Fatal(err)
	}
	pp, tg, obs, err := bench.ParseBenchJSON(okJSON)
	if err != nil {
		t.Fatal(err)
	}
	fromLog := bench.ParseLog(string(okLog))
	obs.LayersOffloaded, obs.LayersTotal, obs.FlashAttention = fromLog.LayersOffloaded, fromLog.LayersTotal, fromLog.FlashAttention
	mem := bench.ParseMemory(string(okLog))
	power := []sensors.Reading{{Name: "power", Value: 21.4, Unit: "W", Scope: sensors.ScopeWholeComputer}}
	ok := func(depth int) bench.DepthResult {
		return bench.DepthResult{Depth: depth, Status: "ok", PP: &pp, TG: &tg, Memory: &mem, SensorsBefore: power, SensorsAfter: power}
	}
	sc := Scrubber{Homes: []string{"/Users/tester"}}
	files := map[string]any{
		"result-ok.json": New(m4, qwen4b(t), build, &obs, []bench.DepthResult{ok(0), ok(8192), ok(32768)}, string(okLog), sc, measure),
		"result-mixed.json": New(m4, qwen4b(t), build, &obs, []bench.DepthResult{
			{Depth: 0, Status: "ok", PP: &pp, TG: &tg, Memory: &mem},
			{Depth: 8192, Status: "did_not_fit", Reason: "out of memory", Memory: &bench.Memory{ModelMiB: mem.ModelMiB}, SensorsBefore: power},
			{Depth: 32768, Status: "error", Reason: "llama-bench exited with status 3", Memory: &bench.Memory{}},
		}, string(okLog), sc, measure),
		"result-predicted.json": New(pi, qwen4b(t), build, &bench.Observed{Backend: "CPU", LayersOffloaded: 37, LayersTotal: 37, FlashAttention: true, TypeK: "f16", TypeV: "f16", Batch: 2048, UBatch: 512, Threads: 4, SplitMode: "layer"}, []bench.DepthResult{
			{Depth: 0, Status: "ok", PP: &pp, TG: &tg, Memory: &mem},
			{Depth: 8192, Status: "ok", PP: &pp, TG: &tg, Memory: &mem},
			{Depth: 32768, Status: "did_not_fit", Reason: "predicted not to fit", Predicted: true, NeedMiB: 8539, UsableMiB: 6144},
		}, "", Scrubber{Homes: []string{"/home/pi"}}, measure),
		"result-max-context.json": New(m4, qwen4b(t), build, &obs, []bench.DepthResult{
			{Depth: 0, Status: "ok", PP: &pp, TG: &tg, Memory: &mem},
			{Depth: 8192, Status: "did_not_fit", Reason: "exceeds model max context"},
			{Depth: 32768, Status: "did_not_fit", Reason: "exceeds model max context"},
		}, "", sc, measure),
	}
	unknown := obs
	unknown.LayersUnknown, unknown.FlashAttentionUnknown = true, true
	files["result-not-recorded.json"] = New(m4, qwen4b(t), build, &unknown, []bench.DepthResult{
		{Depth: 0, Status: "ok", PP: &pp, TG: &tg, Memory: &bench.Memory{ModelMiB: mem.ModelMiB}},
	}, "", sc, measure)
	// A VM that lists no CPU name still writes a valid file.
	vm := pi
	vm.Board, vm.CPU = "", hw.CPUName("processor\t: 0\n", "", "arm64")
	files["result-vm-no-cpu-name.json"] = New(vm, qwen4b(t), build, nil, []bench.DepthResult{{Depth: 0, Status: "error", Reason: "llama-bench exited with status 1", Memory: &bench.Memory{}}}, "", Scrubber{}, measure)
	files["result-nothing-ran.json"] = New(pi, qwen4b(t), build, nil, []bench.DepthResult{{Depth: 0, Status: "error", Reason: "llama-bench exited with status 1", Memory: &bench.Memory{}}}, "", Scrubber{Homes: []string{"/home/pi"}}, measure)
	files["sustained-ok.json"] = NewSustained(m4, qwen4b(t), build, bench.SustainedResult{
		DurationS: 602.4, SustainedTPS: 30.7, FirstMinuteTPS: 36.5, DropPct: 15.89,
		Samples:       []bench.SustainedSample{{OffsetS: 4.1, TPS: 36.5}, {OffsetS: 545.0, TPS: 30.8}, {OffsetS: 602.4, TPS: 30.7}},
		Observed:      &bench.Observed{Backend: "Metal"},
		RawLog:        "=== llama-bench -m /Users/tester/q.gguf -p 0 -n 128 -d 0 -r 1\n",
		SensorsBefore: power, SensorsAfter: power, RunsAfterFirstOmitted: 2,
	}, sc, measure)
	files["sustained-no-sensors.json"] = NewSustained(pi, qwen4b(t), build, bench.SustainedResult{
		DurationS: 600.1, SustainedTPS: 4.9, FirstMinuteTPS: 4.9, Samples: []bench.SustainedSample{{OffsetS: 30, TPS: 4.9}, {OffsetS: 600.1, TPS: 4.9}},
		Observed: &bench.Observed{Backend: "CPU"},
	}, Scrubber{}, measure)
	return files
}

// TestGoldenResult writes result files that CI validates against the result
// schema with a full validator.
func TestGoldenResult(t *testing.T) {
	out := filepath.Join("testdata", "out")
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	for name, r := range goldenFiles(t) {
		b, err := Marshal(r)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(out, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Nothing ran: settings must be null, flags and warnings empty arrays (not null).
	b, _ := os.ReadFile(filepath.Join(out, "result-nothing-ran.json"))
	for _, want := range []string{`"settings": null`, `"flags": []`, `"warnings": []`, `"apple_chip": null`, `"gpu_driver": null`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("nothing-ran result lacks %s:\n%s", want, b)
		}
	}
}

// Every model result the CLI writes matches the methodology repo's v0.2
// schema (copied into testdata), as do the methodology's examples.
func TestResultV02MatchesSchema(t *testing.T) {
	v := loadSchema(t, "testdata/result.schema.json")
	n := 0
	for name, r := range goldenFiles(t) {
		res, ok := r.(Result)
		if !ok {
			continue
		}
		n++
		if res.SchemaVersion != "0.2" || res.Kind != KindModel {
			t.Errorf("%s: schema %s, kind %q", name, res.SchemaVersion, res.Kind)
		}
		b, _ := Marshal(res)
		for _, e := range v.validate(b) {
			t.Errorf("%s: %s", name, e)
		}
	}
	examples, _ := filepath.Glob("testdata/examples/*.json")
	if n < 7 || len(examples) < 2 {
		t.Fatalf("checked %d files and %d examples", n, len(examples))
	}
	for _, ex := range examples {
		b, _ := os.ReadFile(ex)
		for _, e := range v.validate(b) {
			t.Errorf("%s: %s", ex, e)
		}
	}
	// The schema is strict: a v0.1-shaped file doesn't pass as v0.2.
	b, _ := Marshal(goldenFiles(t)["result-ok.json"])
	if errs := v.validate(bytes.Replace(b, []byte(`"kept_from": 3`), []byte(`"kept_from": 1`), 1)); len(errs) == 0 {
		t.Error("a metric with kept_from 1 passed")
	}
}

func TestSustainedFileMatchesSchema(t *testing.T) {
	v := loadSchema(t, "testdata/result.schema.json")
	n := 0
	for name, r := range goldenFiles(t) {
		res, ok := r.(SustainedFile)
		if !ok {
			continue
		}
		n++
		b, _ := Marshal(res)
		for _, e := range v.validate(b) {
			t.Errorf("%s: %s", name, e)
		}
		if !strings.Contains(string(b), `"kind": "sustained"`) || !strings.Contains(string(b), `"schema_version": "0.2"`) {
			t.Errorf("%s:\n%s", name, b)
		}
	}
	if n != 2 {
		t.Errorf("checked %d sustained files, want 2", n)
	}
	// sustained_runs_after_first is required in a sustained file and not
	// allowed in a model file.
	b, _ := Marshal(goldenFiles(t)["sustained-ok.json"])
	if errs := v.validate(bytes.Replace(b, []byte(`"sustained_runs_after_first": 2`), []byte(`"other": 2`), 1)); len(errs) == 0 {
		t.Error("a sustained file without sustained_runs_after_first passed")
	}
	b, _ = Marshal(goldenFiles(t)["result-ok.json"])
	if errs := v.validate(bytes.Replace(b, []byte(`"create_tensor": `), []byte(`"sustained_runs_after_first": 0, "create_tensor": `), 1)); len(errs) == 0 {
		t.Error("a model file with sustained_runs_after_first passed")
	}
}

func TestScrubUsernameOutsideHome(t *testing.T) {
	sc := Scrubber{Homes: []string{"/home/dylan"}, Users: []string{"dylan"}}
	in := "loaded /home/dylan/m.gguf and /mnt/dylan/models/m.gguf and /media/dylan\nat /srv/dylan: done (/x/dylan)"
	want := "loaded ~/m.gguf and /mnt/<user>/models/m.gguf and /media/<user>\nat /srv/<user>: done (/x/<user>)"
	if got := sc.Scrub(in); got != want {
		t.Errorf("got  %q\nwant %q", got, want)
	}
	if got := sc.Scrub("/a/dylan/dylan/b"); got != "/a/<user>/<user>/b" {
		t.Errorf("repeated segment: %q", got)
	}
	for _, s := range []string{"dylanfoo /x/dylans/y /x/my-dylan/z", "user dylan ran it"} {
		if got := sc.Scrub(s); got != s {
			t.Errorf("not a whole path segment, but changed: %q", got)
		}
	}
}

func TestScrubSkipsCommonFolderNames(t *testing.T) {
	sc := Scrubber{Homes: []string{"/home/lib"}, Users: []string{"lib", "root", "share", "Users"}}
	in := "/usr/lib/x.so /usr/share/y /root/z /Users/w"
	if got := sc.Scrub(in); got != in {
		t.Errorf("mangled: %q", got)
	}
}

// Under sudo the process runs as root, but paths are the invoking user's.
func TestScrubSudoUsersHome(t *testing.T) {
	sc := Scrubber{Homes: []string{"/root", "/home/pi"}, Users: []string{"root", "pi"}}
	if got := sc.Scrub("-m /home/pi/m.gguf -o /media/pi/out /root/x"); got != "-m ~/m.gguf -o /media/<user>/out ~/x" {
		t.Errorf("got %q", got)
	}
}

// A home folder is replaced only as a whole path segment (CLI #10).
func TestScrubHomeIsWholeSegment(t *testing.T) {
	sc := Scrubber{Homes: []string{"/home/pi"}}
	for in, want := range map[string]string{
		"/home/pilot/x":           "/home/pilot/x",
		"/home/pi/x and /home/pi": "~/x and ~",
		"(/home/pi) /home/pi:":    "(~) ~:",
		// Only a letter or digit continues the name: anything else after the
		// home still scrubs it, as before v0.3.1 (privacy first).
		"/home/pi.bak/y":          "~.bak/y",
		"/home/pi-old /home/pi_2": "~-old ~_2",
		"open /home/pi.":          "open ~.",
	} {
		if got := sc.Scrub(in); got != want {
			t.Errorf("Scrub(%q) = %q, want %q", in, got, want)
		}
	}
	if got := Scrub("/Users/dylanx/a /Users/dylan/b", "/Users/dylan"); got != "/Users/dylanx/a ~/b" {
		t.Errorf("Scrub = %q", got)
	}
}

// Case doesn't hide a name: macOS disks ignore case, and over-scrubbing is harmless.
func TestScrubIgnoresCase(t *testing.T) {
	sc := Scrubber{Homes: []string{"/Users/Dylan"}, Users: []string{"Dylan"}}
	in := "/users/dylan/m.gguf /Volumes/T7/dylan/llama /mnt/DYLAN/x"
	want := "~/m.gguf /Volumes/T7/<user>/llama /mnt/<user>/x"
	if got := sc.Scrub(in); got != want {
		t.Errorf("got  %q\nwant %q", got, want)
	}
}

// Generic names some machines use as logins are never replaced elsewhere (CLI #10).
func TestGenericNamesAreNotUsers(t *testing.T) {
	for _, u := range []string{"build", "models", "cuda", "nvidia", "ubuntu", "admin", "user", "runner", "ec2-user", "workspace"} {
		sc := Scrubber{Users: []string{u}}
		in := "/src/llama.cpp/" + u + "/bin"
		if got := sc.Scrub(in); got != in {
			t.Errorf("user %q: %q became %q", u, in, got)
		}
	}
	// Their home folders are still scrubbed.
	if got := (Scrubber{Homes: []string{"/home/ubuntu"}, Users: []string{"ubuntu"}}).Scrub("/home/ubuntu/m.gguf"); got != "~/m.gguf" {
		t.Errorf("home not scrubbed: %q", got)
	}
}

func TestWriteSustainedFile(t *testing.T) {
	st := bench.SustainedResult{DurationS: 600, SustainedTPS: 30.7, FirstMinuteTPS: 36.5, DropPct: 15.9,
		Samples:  []bench.SustainedSample{{OffsetS: 4.1, TPS: 36.5}, {OffsetS: 600.2, TPS: 30.7}},
		Observed: &bench.Observed{Backend: "Metal"}, RawLog: "=== llama-bench -m /Users/dylan/q.gguf", RunsAfterFirstOmitted: 142}
	r := NewSustained(m4, qwen4b(t), build, st, Scrubber{Homes: []string{"/Users/dylan"}}, measure)
	path, err := WriteSustained(r, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(path) != "20261206-200102_sustained.json" {
		t.Errorf("file = %s", filepath.Base(path))
	}
	b, _ := os.ReadFile(path)
	for _, want := range []string{`"kind": "sustained"`, `"sustained_tps": 30.7`, `"offset_s": 600.2`, `"backend": "Metal"`, `"id": "qwen3-4b"`, `-m ~/q.gguf`, `"sustained_runs_after_first": 142`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("sustained file lacks %s:\n%s", want, b)
		}
	}
}

// Spec v0.2 section 10: "slowed during measurement" when repeat 7 is more
// than 5% below repeat 3 and repeats 6 and 7 are both below repeats 3 and 4.
func TestSlowedDuringMeasurementRule(t *testing.T) {
	cases := []struct {
		name    string
		samples []float64
		want    bool
	}{
		// The Mac at 8K (v0.1: 155.2, 151.9, 146.8 over repeats 3-5), as 7 repeats.
		{"steady slide", []float64{157.5, 156.9, 155.2, 155.7, 153.0, 151.9, 146.8}, true},
		{"one low repeat amid scatter", []float64{150, 151, 155, 154, 155, 156, 146}, false},
		{"slide under 5%", []float64{157, 156, 155.2, 155.0, 153.0, 151.9, 148.0}, false},
		{"flat", []float64{316.6, 315.9, 315.9, 316.8, 316.8, 316.2, 316.4}, false},
		{"repeat 6 above repeat 4", []float64{157, 156, 155.2, 150.0, 153.0, 151.0, 140.0}, false},
		{"not 7 repeats", []float64{155.2, 151.9, 146.8}, false},
	}
	for _, c := range cases {
		notes := MetricNotes(metric(c.samples...))
		if got := slices.Contains(notes, NoteSlowed); got != c.want {
			t.Errorf("%s: notes = %v, want slowed_during_measurement: %v", c.name, notes, c.want)
		}
	}
	// The note is shown on the measurement and isn't a warning: it's compared as normal.
	r := New(m4, qwen4b(t), build, metalObserved(), []bench.DepthResult{
		{Depth: 8192, Status: "ok", PP: metric(157.5, 156.9, 155.2, 155.7, 153.0, 151.9, 146.8), TG: metric(23.8, 23.8, 23.8, 23.8, 23.8, 23.8, 23.8)},
	}, "", Scrubber{}, measure)
	if !slices.Equal(r.Results[0].PP.Notes, []string{"slowed_during_measurement"}) || len(r.Results[0].TG.Notes) != 0 || len(r.Warnings) != 0 {
		t.Errorf("pp notes %v, tg notes %v, warnings %v", r.Results[0].PP.Notes, r.Results[0].TG.Notes, r.Warnings)
	}
}

// Unstable looks at repeats 3-7 only: the Mac's 32K warm-up ramp isn't
// instability once discarded; scatter within repeats 3-7 still is.
func TestUnstableUsesRepeatsThreeToSeven(t *testing.T) {
	ramp := &bench.Metric{MedianTPS: 70.0, StddevTPS: 9.6, SamplesTPS: []float64{44.9, 60.6, 70.0, 70.0, 70.6, 70.3, 70.5}}
	if notes := MetricNotes(ramp); slices.Contains(notes, NoteUnstable) {
		t.Errorf("warm-up ramp: notes = %v, want not unstable", notes)
	}
	scatter := metric(70, 70, 60, 75, 62, 80, 70)
	if notes := MetricNotes(scatter); !slices.Contains(notes, NoteUnstable) {
		t.Errorf("scatter in repeats 3-7: notes = %v, want unstable", notes)
	}
	_, warnings := Checks(m4, metalObserved(), []bench.DepthResult{{Depth: 0, Status: "ok", PP: ramp, TG: metric(36, 36, 36, 36, 36, 36, 36)}})
	if len(warnings) != 0 {
		t.Errorf("warnings = %v, want none", warnings)
	}
}

// Sensor readings are stored per depth, before and after; a depth with none
// records null ("not available"), never zeros.
func TestSensorsPerDepth(t *testing.T) {
	gpu := []sensors.Reading{{Device: "GPU 0", Name: "power", Value: 287.4, Unit: "W", Scope: sensors.ScopeGPUCard}}
	d0 := okDepth(0, metric(36, 36, 36, 36, 36, 36, 36))
	d0.SensorsBefore, d0.SensorsAfter = gpu, []sensors.Reading{}
	r := New(m4, qwen4b(t), build, metalObserved(), []bench.DepthResult{d0}, "", Scrubber{}, measure)
	b, _ := Marshal(r)
	for _, want := range []string{`"sensors_before": [`, `"scope": "GPU card"`, `"device": "GPU 0"`, `"sensors_after": null`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("result lacks %s:\n%s", want, b)
		}
	}
}

// The raw log is written without the two omitted line types, which are
// counted; memory is written per depth, null where it wasn't recorded.
func TestLogTrimmedAndMemoryPerDepth(t *testing.T) {
	raw := "=== llama-bench -m /Users/dylan/q.gguf\ncreate_tensor: loading tensor blk.0\nllama_graph_n_input_tensors: x\nllama_graph_n_input_tensors: y\nload_tensors: offloaded 37/37 layers to GPU\n"
	model, ctx, work := 2680.19, 72.0, 337.79
	total := model + ctx + work
	d0 := okDepth(0, metric(36, 36, 36, 36, 36, 36, 36))
	d0.Memory = &bench.Memory{ModelMiB: &model, ContextMiB: &ctx, WorkingMiB: &work, TotalMiB: &total}
	d1 := okDepth(8192, metric(24, 24, 24, 24, 24, 24, 24))
	d1.Memory = &bench.Memory{ModelMiB: &model}
	r := New(m4, qwen4b(t), build, metalObserved(), []bench.DepthResult{d0, d1}, raw, Scrubber{Homes: []string{"/Users/dylan"}}, measure)
	if strings.Contains(r.RawLog, "create_tensor") || strings.Contains(r.RawLog, "llama_graph") || !strings.Contains(r.RawLog, "-m ~/q.gguf") || !strings.Contains(r.RawLog, "offloaded 37/37") {
		t.Errorf("raw log = %q", r.RawLog)
	}
	if r.LogOmitted["create_tensor"] != 1 || r.LogOmitted["llama_graph_n_input_tensors"] != 2 {
		t.Errorf("log_omitted = %v", r.LogOmitted)
	}
	b, _ := Marshal(r)
	for _, want := range []string{`"model_mib": 2680.19`, `"context_cache_mib": 72`, `"working_buffers_mib": 337.79`, `"total_mib": 3089.98`, `"context_cache_mib": null`, `"total_mib": null`, `"log_omitted": {`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("result lacks %s", want)
		}
	}
}

// Review focus 5: settings whose log line was missing are null ("not
// recorded"), never 0 or false; the CPU-fallback check then rests on the backend.
func TestSettingsNotRecordedAreNull(t *testing.T) {
	obs := metalObserved()
	obs.LayersOffloaded, obs.LayersTotal, obs.LayersUnknown = 0, 0, true
	obs.FlashAttention, obs.FlashAttentionUnknown = false, true
	r := New(m4, qwen4b(t), build, obs, []bench.DepthResult{okDepth(0, metric(36, 36, 36, 36, 36, 36, 36))}, "", Scrubber{}, measure)
	b, _ := Marshal(r)
	for _, want := range []string{`"gpu_layers_offloaded": null`, `"gpu_layers_total": null`, `"flash_attention": null`, `"backend": "Metal"`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("result lacks %s", want)
		}
	}
	if len(r.Flags) != 0 {
		t.Errorf("flags = %v: unknown layers on Metal must not flag cpu_fallback", r.Flags)
	}
	obs.Backend = "CPU"
	if flags, _ := Checks(m4, obs, nil); !slices.Contains(flags, FlagCPUFallback) {
		t.Error("CPU backend on an Apple chip must still flag cpu_fallback")
	}
}

// Review focus 3: the file says whether a "did not fit" was predicted, with
// both figures, and an attempted one says predicted false without them.
func TestPredictedDidNotFitInFile(t *testing.T) {
	r := New(pi, qwen4b(t), build, &bench.Observed{Backend: "CPU", LayersTotal: 37}, []bench.DepthResult{
		{Depth: 8192, Status: "did_not_fit", Reason: "out of memory (killed by the system)"},
		{Depth: 32768, Status: "did_not_fit", Reason: "predicted not to fit", Predicted: true, NeedMiB: 8539, UsableMiB: 6144},
	}, "", Scrubber{}, measure)
	if a, p := r.Results[0], r.Results[1]; a.Predicted == nil || *a.Predicted || a.NeedMiB != nil || p.Predicted == nil || !*p.Predicted || *p.NeedMiB != 8539 || *p.UsableMiB != 6144 {
		t.Errorf("attempted %+v, predicted %+v", a, p)
	}
	b, _ := Marshal(r)
	for _, want := range []string{`"predicted": true`, `"need_mib": 8539`, `"usable_mib": 6144`, `"predicted": false`} {
		if !strings.Contains(string(b), want) {
			t.Errorf("file lacks %s", want)
		}
	}
}
