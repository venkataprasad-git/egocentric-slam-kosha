#!/usr/bin/env bash
# strip ANSI colour codes and projectaria/vrs log lines from stdin
sed -u 's/\x1b\[[0-9;]*m//g' | grep -v --line-buffered "\[ProgressLogger\]\|\[TelemetryLogger\]\|\[MultiRecordFileReader\]\|\[VrsDataProvider\]\|\[DeviceCalibration\]\|SyntaxWarning\|^\s*\"\"\"Return\|^\s*\"\"\"Homogeneous\|^$"
