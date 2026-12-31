# Sensor outputs used by the tests

- `ioreg-ac.txt`: real output of `ioreg -rw0 -c AppleSmartBattery` on an M4
  MacBook Air on its 30 W adapter, cut down to the two fields the CLI reads
  (`ExternalConnected` and `PowerTelemetryData`). Everything else, including
  serial numbers, was removed, and the registry id was zeroed.
- `ioreg-battery.txt`: the same, edited to look like the MacBook on battery
  (`ExternalConnected = No`, `SystemPowerIn = 0`).
- `nvidia-smi-2gpus.csv`, `vcgencmd-*.txt`: **synthetic**, written from the
  documented formats of `nvidia-smi --query-gpu=… --format=csv` and of the
  Raspberry Pi's `vcgencmd measure_temp`, `get_throttled` and
  `pmic_read_adc`. They are not captures from real machines; CLI v0.4
  Task 8 checks them against the real outputs.
- `nvidia-smi-event-header.csv`: shaped like the real output on an A100
  (driver 595) and an RTX 5060 Ti (driver 620): queried with
  `clocks_throttle_reasons.active`, they print the header as
  `clocks_event_reasons.active`. The values are synthetic.
- `nvidia-smi-2gpus-power-temp.csv`: **synthetic**, the answer to the last
  fallback query (power and temperature only).
