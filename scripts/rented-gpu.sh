#!/usr/bin/env bash
# Run the Isometron benchmark on a rented NVIDIA GPU machine (RunPod, Vast.ai,
# or any Linux x86-64 box with an NVIDIA driver for CUDA 12.8 or newer).
#
#   ./rented-gpu.sh [--models ID,ID] [--version vX.Y.Z]
#
# It downloads llama.cpp's pinned CUDA build and the isometron release
# (checked against checksums.txt), saves a record of the host, runs the
# benchmark, and prints the command to copy the results home. Running it again
# skips what is already done. Run it inside tmux so a dropped SSH connection
# doesn't stop the benchmark.
set -euo pipefail

# redact_host_record removes what identifies this machine or its rental from
# the host record (stdin to stdout): GPU serials, UUIDs and board, part and
# PCI IDs, and the RunPod / Vast.ai IDs. Model, driver, PCIe link, power
# limits and clocks stay.
redact_host_record() {
	awk '
	BEGIN {
		n = split("serial number|gpu uuid|gpu pdi|board id|gpu part number|module id|bus id|bus|device|domain|minor number|image version", keys, "|")
		for (i = 1; i <= n; i++) drop[keys[i]] = 1
		h = "[0-9A-Fa-f]"
		busid = h h h h h h h h ":" h h ":" h h "\\." h # 00000000:C1:00.0, also in the nvidia-smi table
	}
	/^(runpod_pod_id|vast_container_label):/ { next }
	{
		line = $0
		gsub(busid, "(bus id removed)", line)
		if (index(line, " : ") > 0) {
			key = line
			sub(/[ \t]*:.*/, "", key)
			sub(/^[ \t]+/, "", key)
			key = tolower(key)
			if ((key in drop) || key ~ /serial|uuid/) {
				sub(/ : .*/, " : (removed)", line)
			}
		}
		print line
	}'
}

# cgroup_limits prints the container's memory and CPU limits, each with the
# file it came from (cgroup v2 memory.max and cpu.max; v1 memory.limit_in_bytes
# and cpu.cfs_quota_us / cpu.cfs_period_us), and the process's cgroup v2 and
# v1 cpu lines from /proc/self/cgroup. A CPU quota can also sit on the
# process's own cgroup or a parent (a container sharing the host's cgroup
# namespace), so it also prints each cpu.max along the v2 path and each cfs
# quota / period along the v1 cpu path, from the process's cgroup up to (not
# including) the root. Paths are masked with mask_ids. $1 is a root folder
# for tests, empty on a real host; $2 is the hostname for tests. Files that
# aren't there are left out.
cgroup_limits() {
	local root="${1:-}" host="${2:-$(hostname 2>/dev/null || true)}" f d p line v2="" v1=""
	for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
		if [ -r "$root$f" ]; then echo "cgroup_memory_limit ($f): $(cat "$root$f")"; fi
	done
	if [ -r "$root/proc/self/cgroup" ]; then
		v2=$(awk '/^0::/ { sub(/^0::/, ""); p = $0 } END { print p }' "$root/proc/self/cgroup")
		v1=$(awk -F: '("," $2 ",") ~ /,cpu,/ { sub(/^[^:]*:[^:]*:/, ""); p = $0 } END { print p }' "$root/proc/self/cgroup")
	fi
	f=/sys/fs/cgroup/cpu.max
	if [ -r "$root$f" ]; then echo "cgroup_cpu_limit ($f): $(cat "$root$f")"; fi
	while IFS= read -r p; do
		f="/sys/fs/cgroup$p/cpu.max"
		if [ -r "$root$f" ]; then echo "cgroup_cpu_limit ($(mask_ids "$f" "$host")): $(cat "$root$f")"; fi
	done < <(cgroup_levels "$v2")
	for d in /sys/fs/cgroup/cpu /sys/fs/cgroup/cpu,cpuacct; do
		if [ -r "$root$d/cpu.cfs_quota_us" ]; then
			for f in "$d/cpu.cfs_quota_us" "$d/cpu.cfs_period_us"; do
				if [ -r "$root$f" ]; then echo "cgroup_cpu_limit ($f): $(cat "$root$f")"; fi
			done
			while IFS= read -r p; do
				for f in "$d$p/cpu.cfs_quota_us" "$d$p/cpu.cfs_period_us"; do
					if [ -r "$root$f" ]; then echo "cgroup_cpu_limit ($(mask_ids "$f" "$host")): $(cat "$root$f")"; fi
				done
			done < <(cgroup_levels "$v1")
			break
		fi
	done
	if [ -r "$root/proc/self/cgroup" ]; then
		awk -F: '($1 == "0" && $2 == "") || ("," $2 ",") ~ /,cpu,/ { print "proc_self_cgroup: " $0 }' "$root/proc/self/cgroup" |
			while IFS= read -r line; do
				mask_ids "$line" "$host"
			done
	fi
	return 0
}

# cgroup_levels prints a cgroup path from /proc/self/cgroup and each of its
# parents, deepest first, leaving out the root: "/a/b" prints "/a/b" and
# "/a". It prints nothing for the root, or for a path that is not absolute or
# contains "..", as a cgroup outside the namespace's root shows.
cgroup_levels() {
	local p
	p=$(printf '%s' "$1" | tr -s /)
	case "$p" in /*) ;; *) return 0 ;; esac
	case "$p/" in */../*) return 0 ;; esac
	p=${p%/}
	while [ -n "$p" ]; do
		printf '%s\n' "$p"
		p=${p%/*}
	done
}

# mask_ids prints $1 with the hostname $2 removed, in full and before its
# first dot, as is and systemd-escaped ("-" as "\x2d") (LXC, LXD and
# systemd-nspawn name the cgroup after the container), then container and
# pod IDs removed (UUIDs and runs of 12 or more hex digits; a container's
# hostname is often its ID). The hostname goes first, so a hex run inside it
# can't leave the rest of it behind.
mask_ids() {
	local s="$1" host="$2" esc name
	if [ -n "$host" ]; then
		esc=$(printf '%s\n' "$host" | sed 's/-/\\x2d/g')
		for name in "$host" "${host%%.*}" "$esc" "${esc%%.*}"; do
			if [ -n "$name" ]; then s=${s//"$name"/(host removed)}; fi
		done
	fi
	printf '%s\n' "$s" |
		sed -E 's/[0-9a-fA-F]{8}[-_][0-9a-fA-F]{4}[-_][0-9a-fA-F]{4}[-_][0-9a-fA-F]{4}[-_][0-9a-fA-F]{12}/(id removed)/g; s/[0-9a-fA-F]{12,}/(id removed)/g'
}

# unpack_llama extracts llama.cpp's release archive and its CUDA runtime into
# a staging folder and moves the result to $LLAMA_DIR only when both
# succeeded, so an interrupted unpack never leaves a half-installed llama-bench
# for the next run to find.
unpack_llama() {
	local tarball="$1" cudart="$2" stage="$WORK/.llama-staging"
	rm -rf "$stage"
	mkdir -p "$stage"
	tar xzf "$tarball" --no-same-owner -C "$stage" &&
		tar xzf "$cudart" --no-same-owner --strip-components=1 -C "$stage/llama-$LLAMA_TAG" &&
		[ -x "$stage/llama-$LLAMA_TAG/llama-bench" ] || {
		rm -rf "$stage"
		return 1
	}
	# Each step says when it fails: under `unpack_llama … || die`, bash turns
	# set -e off inside the function, so a failed mv would otherwise pass.
	install_llama_from "$stage/llama-$LLAMA_TAG" || {
		rm -rf "$stage"
		return 1
	}
	rm -rf "$stage" || return 1
}

# install_llama_from moves a complete llama.cpp folder into place.
install_llama_from() {
	rm -rf "$LLAMA_DIR" || return 1
	mv "$1" "$LLAMA_DIR" || return 1
}

# Tests load the functions above without running anything.
if [ -n "${ISOMETRON_SOURCE_ONLY:-}" ]; then
	# shellcheck disable=SC2317 # exit runs when the script is executed, not sourced
	return 0 2>/dev/null || exit 0
fi

ISOMETRON_VERSION="v0.4.1"
MODELS=""

usage() {
	sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
	case "$1" in
	--models)
		MODELS="${2:?--models needs a value}"
		shift 2
		;;
	--version)
		ISOMETRON_VERSION="${2:?--version needs a value}"
		shift 2
		;;
	-h | --help)
		usage
		exit 0
		;;
	*)
		echo "unknown argument: $1" >&2
		usage >&2
		exit 2
		;;
	esac
done

log() { printf '\n==> %s\n' "$*"; }
die() {
	printf 'error: %s\n' "$*" >&2
	exit 1
}

[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "this script is for Linux x86-64 machines"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this machine has no NVIDIA driver"
command -v curl >/dev/null || die "curl is required"
command -v sha256sum >/dev/null || die "sha256sum is required"

if [ -d /workspace ] && [ -w /workspace ]; then
	WORK=/workspace/isometron
else
	WORK="$HOME/isometron"
fi
mkdir -p "$WORK"
cd "$WORK"
log "Working in $WORK"

# Keep model downloads (tens of GB) next to everything else: on RunPod the
# container disk is small and /workspace is the big volume.
export XDG_CACHE_HOME="$WORK/cache"
mkdir -p "$XDG_CACHE_HOME"
need_gb=60
free_gb="$(df -Pk "$WORK" | awk 'NR==2 {print int($4 / 1048576)}')"
if [ "$free_gb" -lt "$need_gb" ]; then
	echo "warning: $WORK has ${free_gb} GB free; running every model that fits a 24 GB GPU needs about ${need_gb} GB. Use --models to run fewer." >&2
fi

# The pinned llama.cpp build comes from the isometron release's source tree,
# so the script and the CLI always agree.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$SCRIPT_DIR/llama-cpp-version" ]; then
	LLAMA_TAG="$(tr -d '[:space:]' <"$SCRIPT_DIR/llama-cpp-version")"
else
	LLAMA_TAG="$(curl -fsSL "https://raw.githubusercontent.com/isometron/cli/$ISOMETRON_VERSION/scripts/llama-cpp-version" | tr -d '[:space:]')"
fi
[ -n "$LLAMA_TAG" ] || die "could not read the pinned llama.cpp build"
log "llama.cpp $LLAMA_TAG, isometron $ISOMETRON_VERSION"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# --- llama.cpp -------------------------------------------------------------
LLAMA_DIR="$WORK/llama-$LLAMA_TAG"
LLAMA_BENCH="$LLAMA_DIR/llama-bench"
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG"

build_llama_from_source() {
	log "Building llama.cpp $LLAMA_TAG from source (CUDA)"
	command -v nvcc >/dev/null || die "the download failed and nvcc isn't installed, so llama.cpp can't be built here"
	command -v cmake >/dev/null || die "the download failed and cmake isn't installed, so llama.cpp can't be built here"
	rm -rf "$WORK/llama.cpp-src"
	git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$WORK/llama.cpp-src"
	# A shallow clone has one commit, so llama.cpp would call itself build 1;
	# give it the real build number from the tag.
	cmake -S "$WORK/llama.cpp-src" -B "$WORK/llama.cpp-src/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
		-DLLAMA_BUILD_NUMBER="${LLAMA_TAG#b}"
	cmake --build "$WORK/llama.cpp-src/build" --target llama-bench -j "$(nproc)"
	local stage="$WORK/.llama-staging"
	rm -rf "$stage"
	mkdir -p "$stage/llama-$LLAMA_TAG"
	cp -a "$WORK/llama.cpp-src/build/bin/." "$stage/llama-$LLAMA_TAG/"
	install_llama_from "$stage/llama-$LLAMA_TAG"
	rm -rf "$stage"
}

if [ -x "$LLAMA_BENCH" ]; then
	log "llama-bench already present"
else
	log "Downloading llama.cpp $LLAMA_TAG (CUDA 12.8 build)"
	tarball="llama-$LLAMA_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz"
	cudart="cudart-llama-$LLAMA_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz"
	if curl -fL# --retry 3 -o "$tarball.part" "$LLAMA_URL/$tarball" &&
		curl -fL# --retry 3 -o "$cudart.part" "$LLAMA_URL/$cudart"; then
		mv "$tarball.part" "$tarball"
		mv "$cudart.part" "$cudart"
		unpack_llama "$tarball" "$cudart" || die "could not unpack llama.cpp $LLAMA_TAG; run the script again to download it again"
		rm -f "$tarball" "$cudart"
	else
		rm -f "$tarball.part" "$cudart.part"
		build_llama_from_source
	fi
fi
export LD_LIBRARY_PATH="$LLAMA_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# --- isometron -------------------------------------------------------------
ISO_VER="${ISOMETRON_VERSION#v}"
ISO_DIR="$WORK/isometron-$ISO_VER"
ISOMETRON="$ISO_DIR/isometron"
if [ -x "$ISOMETRON" ]; then
	log "isometron $ISO_VER already present"
else
	log "Downloading isometron $ISO_VER"
	archive="isometron_${ISO_VER}_linux_amd64.tar.gz"
	base="https://github.com/isometron/cli/releases/download/$ISOMETRON_VERSION"
	mkdir -p "$ISO_DIR"
	(
		cd "$ISO_DIR"
		curl -fsSL --retry 3 -O "$base/$archive" &&
			curl -fsSL --retry 3 -O "$base/checksums.txt" &&
			sha256sum --ignore-missing -c checksums.txt &&
			tar xzf "$archive" --no-same-owner &&
			rm -f "$archive"
	) || {
		rm -rf "$ISO_DIR"
		die "could not download or verify isometron $ISO_VER"
	}
fi
"$ISOMETRON" version

# --- host record -----------------------------------------------------------
RESULTS="$WORK/isometron-results"
mkdir -p "$RESULTS"
HOST_RECORD="$RESULTS/host-$(date -u +%Y%m%d-%H%M%S).txt"
log "Saving the host record to $HOST_RECORD"
{
	echo "# Host record for an isometron run (not uploaded anywhere; serials and IDs removed)"
	echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
	echo "isometron: $ISOMETRON_VERSION  llama.cpp: $LLAMA_TAG"
	echo "runpod_gpu_count: ${RUNPOD_GPU_COUNT:-}"
	echo "nproc: $(nproc)"
	cgroup_limits
	echo
	echo "## free -b"
	free -b
	echo
	echo "## lscpu"
	lscpu 2>/dev/null || cat /proc/cpuinfo
	echo
	echo "## nvidia-smi"
	nvidia-smi
	echo
	echo "## nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits"
	nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits
	echo
	echo "## nvidia-smi -q (PCIe link, power limits, clocks)"
	nvidia-smi -q
} 2>&1 | redact_host_record >"$HOST_RECORD"

# --- check llama-bench starts ---------------------------------------------
missing_libs() { ldd "$LLAMA_BENCH" 2>/dev/null | awk '/not found/ {print $1}' | sort -u; }

# Minimal images lack the OpenMP runtime that llama.cpp's CPU code uses.
if grep -q '^libgomp' <<<"$(missing_libs)" && command -v apt-get >/dev/null && [ "$(id -u)" = 0 ]; then
	log "Installing libgomp1 (OpenMP runtime needed by llama.cpp)"
	apt-get update -qq && apt-get install -y -qq libgomp1 >/dev/null
fi

if ! version_out="$("$LLAMA_BENCH" --version 2>&1)"; then
	printf '%s\n' "$version_out" | tail -n 5 >&2
	missing="$(missing_libs | tr '\n' ' ')"
	if [ -n "$missing" ]; then
		die "llama-bench is missing libraries: $missing(libcuda comes with the NVIDIA driver; others with the OS packages)"
	fi
	die "llama-bench won't start. Check that the driver supports CUDA 12.8 or newer (top right of 'nvidia-smi')."
fi
printf '%s\n' "$version_out" | tail -n 3

# --- benchmark -------------------------------------------------------------
log "Running the benchmark"
args=(run --yes --llama-bench "$LLAMA_BENCH" --out "$RESULTS")
[ -n "$MODELS" ] && args+=(--models "$MODELS")
"$ISOMETRON" "${args[@]}"

# --- copy home -------------------------------------------------------------
log "Done. To copy the results home, run this on YOUR computer (not on this machine):"
if [ -n "${RUNPOD_PUBLIC_IP:-}" ] && [ -n "${RUNPOD_TCP_PORT_22:-}" ]; then
	echo "  scp -P $RUNPOD_TCP_PORT_22 -r root@$RUNPOD_PUBLIC_IP:$RESULTS ."
else
	echo "  scp -P <ssh port> -r root@<machine address>:$RESULTS ."
fi
echo "Then terminate the machine (stopped machines still bill for disk)."
