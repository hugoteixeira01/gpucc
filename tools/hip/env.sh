# Source this before building with ROCm 7.2 on Ubuntu 26.04 (WSL):
#   source tools/hip/env.sh
#
# ROCm 7.2's bundled lld links against libxml2.so.2, but Ubuntu 26.04 only ships
# libxml2.so.16 (no sudo-free legacy package). lld only uses libxml2 for COFF
# manifest merging, never for amdgcn ELF links, so a private soname symlink is
# enough. It lives in ~/.local and affects nothing outside this shell.
# The harmless "no version information available" warnings are filtered by the Makefile.
_compat="$HOME/.local/lib/rocm-compat"
if [ ! -e "$_compat/libxml2.so.2" ]; then
  mkdir -p "$_compat"
  ln -sf /usr/lib/x86_64-linux-gnu/libxml2.so.16 "$_compat/libxml2.so.2"
fi
export LD_LIBRARY_PATH="$_compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm-7.2.0}"
export HIP_OFFLOAD_ARCH="${HIP_OFFLOAD_ARCH:-gfx1100}"
unset _compat
