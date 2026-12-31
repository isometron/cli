package sensors

import (
	"context"
	"regexp"
	"strconv"
)

var (
	externalConnectedRe = regexp.MustCompile(`"ExternalConnected" = (Yes|No)`)
	systemPowerInRe     = regexp.MustCompile(`"SystemPowerIn"=(\d+)`)
)

// mac reads a MacBook's whole-computer input power (SystemPowerIn, in mW,
// from the battery's power telemetry), only while it is on AC power: on
// battery the figure isn't the computer's draw. Macs without a battery
// (mini, Studio) have no AppleSmartBattery and report nothing.
func mac(ctx context.Context) []Reading {
	b, err := run(ctx, "ioreg", "-rw0", "-c", "AppleSmartBattery")
	if err != nil {
		return nil
	}
	if m := externalConnectedRe.FindSubmatch(b); m == nil || string(m[1]) != "Yes" {
		return nil
	}
	m := systemPowerInRe.FindSubmatch(b)
	if m == nil {
		return nil
	}
	mw, err := strconv.ParseFloat(string(m[1]), 64)
	if err != nil || mw <= 0 {
		return nil
	}
	return []Reading{{Name: "power", Value: mw / 1000, Unit: "W", Scope: ScopeWholeComputer}}
}
