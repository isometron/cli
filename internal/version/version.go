// Package version holds the CLI and spec versions.
package version

import "github.com/isometron/cli/internal/spec"

// Version is the CLI version. Release builds set it with:
//
//	-ldflags "-X github.com/isometron/cli/internal/version.Version=0.1.0"
var Version = "dev"

// SpecVersion is the Isometron benchmark spec this CLI implements.
const SpecVersion = spec.Version
