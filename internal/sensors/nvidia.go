package sensors

import (
	"context"
	"fmt"
	"strconv"
	"strings"
)

// nvidiaFields are queried in this order; the header row confirms them.
var nvidiaFields = []struct{ query, name, unit string }{
	{"power.draw", "power", "W"},
	{"temperature.gpu", "temperature", "C"},
	{"clocks_throttle_reasons.active", "throttle_reasons", "bitmask"},
}

// nvidia reads each GPU's power draw, temperature and active clock-throttle
// reasons from nvidia-smi. Values it reports as [N/A] or [Not Supported] are
// left out.
func nvidia(ctx context.Context) []Reading {
	var queries []string
	for _, f := range nvidiaFields {
		queries = append(queries, f.query)
	}
	b, err := run(ctx, "nvidia-smi", "--query-gpu="+strings.Join(queries, ","), "--format=csv")
	if err != nil {
		return nil
	}
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) < 2 || !strings.HasPrefix(strings.TrimSpace(lines[0]), nvidiaFields[0].query) {
		return nil
	}
	var out []Reading
	for i, line := range lines[1:] {
		cols := strings.Split(line, ",")
		if len(cols) != len(nvidiaFields) {
			continue
		}
		for j, f := range nvidiaFields {
			v, ok := nvidiaValue(cols[j])
			if !ok {
				continue
			}
			out = append(out, Reading{Device: fmt.Sprintf("GPU %d", i), Name: f.name, Value: v, Unit: f.unit, Scope: ScopeGPUCard})
		}
	}
	return out
}

// nvidiaValue reads "287.41 W", "64" or "0x0000000000000004".
func nvidiaValue(s string) (float64, bool) {
	s = strings.TrimSpace(s)
	s = strings.TrimSpace(strings.TrimSuffix(s, " W"))
	if strings.HasPrefix(s, "0x") {
		n, err := strconv.ParseUint(s[2:], 16, 64)
		return float64(n), err == nil
	}
	v, err := strconv.ParseFloat(s, 64)
	return v, err == nil
}
