package sensors

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
)

type nvidiaField struct{ query, name, unit string }

var (
	nvidiaPower       = nvidiaField{"power.draw", "power", "W"}
	nvidiaTemperature = nvidiaField{"temperature.gpu", "temperature", "C"}
)

// nvidiaQueries are tried in order until nvidia-smi accepts one: the
// throttle reasons under their old name (accepted by drivers 595 and 620,
// which print the header under the new name), under the new name
// (clocks_event_reasons, for a driver that drops the old one), then power and
// temperature only. The first column's header confirms the output.
var nvidiaQueries = [][]nvidiaField{
	{nvidiaPower, nvidiaTemperature, {"clocks_throttle_reasons.active", "throttle_reasons", "bitmask"}},
	{nvidiaPower, nvidiaTemperature, {"clocks_event_reasons.active", "throttle_reasons", "bitmask"}},
	{nvidiaPower, nvidiaTemperature},
}

// nvidia reads each GPU's power draw, temperature and active clock-throttle
// reasons from nvidia-smi. Values it reports as [N/A] or [Not Supported] are
// left out.
func nvidia(ctx context.Context) []Reading {
	for _, fields := range nvidiaQueries {
		var queries []string
		for _, f := range fields {
			queries = append(queries, f.query)
		}
		b, err := run(ctx, "nvidia-smi", "--query-gpu="+strings.Join(queries, ","), "--format=csv")
		if err != nil {
			// Not installed, timed out or interrupted: another query won't help.
			if errors.Is(err, exec.ErrNotFound) || errors.Is(err, context.DeadlineExceeded) || ctx.Err() != nil {
				return nil
			}
			continue // most likely a field this driver doesn't know
		}
		return nvidiaReadings(string(b), fields)
	}
	return nil
}

// nvidiaReadings reads nvidia-smi's CSV answer to a query for fields.
func nvidiaReadings(csv string, fields []nvidiaField) []Reading {
	lines := strings.Split(strings.TrimSpace(csv), "\n")
	if len(lines) < 2 || !strings.HasPrefix(strings.TrimSpace(lines[0]), fields[0].query) {
		return nil
	}
	var out []Reading
	for i, line := range lines[1:] {
		cols := strings.Split(line, ",")
		if len(cols) != len(fields) {
			continue
		}
		for j, f := range fields {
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
