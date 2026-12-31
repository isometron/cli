package sensors

import (
	"context"
	"regexp"
	"strconv"
	"strings"
)

var (
	piTempRe      = regexp.MustCompile(`^temp=([0-9.]+)'C`)
	piThrottledRe = regexp.MustCompile(`^throttled=0x([0-9a-fA-F]+)`)
	pmicRe        = regexp.MustCompile(`^\s*(\S+)_([AV]) (?:current|volt)\(\d+\)=([0-9.]+)[AV]\s*$`)
)

// pi reads a Raspberry Pi's chip temperature, throttle flags and board power
// with vcgencmd. Board power is the sum of current × voltage over the PMIC's
// rails (pmic_read_adc, Raspberry Pi 5).
func pi(ctx context.Context) []Reading {
	var out []Reading
	if b, err := run(ctx, "vcgencmd", "measure_temp"); err == nil {
		if m := piTempRe.FindSubmatch(b); m != nil {
			if v, err := strconv.ParseFloat(string(m[1]), 64); err == nil {
				out = append(out, Reading{Name: "temperature", Value: v, Unit: "C", Scope: ScopeChip})
			}
		}
	}
	if b, err := run(ctx, "vcgencmd", "get_throttled"); err == nil {
		if m := piThrottledRe.FindSubmatch(b); m != nil {
			if v, err := strconv.ParseUint(string(m[1]), 16, 64); err == nil {
				out = append(out, Reading{Name: "throttled", Value: float64(v), Unit: "bitmask", Scope: ScopeBoard})
			}
		}
	}
	if b, err := run(ctx, "vcgencmd", "pmic_read_adc"); err == nil {
		if w, ok := pmicPower(string(b)); ok {
			out = append(out, Reading{Name: "power", Value: w, Unit: "W", Scope: ScopeBoard})
		}
	}
	return out
}

// pmicPower sums current × voltage over the rails that report both.
func pmicPower(s string) (float64, bool) {
	amps, volts := map[string]float64{}, map[string]float64{}
	for _, line := range strings.Split(s, "\n") {
		m := pmicRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		v, err := strconv.ParseFloat(m[3], 64)
		if err != nil {
			continue
		}
		if m[2] == "A" {
			amps[m[1]] = v
		} else {
			volts[m[1]] = v
		}
	}
	var total float64
	pairs := 0
	for rail, a := range amps {
		if v, ok := volts[rail]; ok {
			total += a * v
			pairs++
		}
	}
	return total, pairs > 0
}
