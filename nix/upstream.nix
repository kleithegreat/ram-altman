# llama.cpp at the pinned upstream revision with SM86 CUDA, and the wrapper that puts a launcher in front of it.
# Shared by NemoChonk (patched) and Cascade (stock). Qwen4 uses the older nixpkgs release instead.
{ pkgs, cuda, cudaFlags, source }:
rec {
  engine = pkgs.stdenv.mkDerivation {
    pname = "llama-cpp-upstream-sm86";
    version = builtins.substring 0 8 source.rev;
    src = source;
    nativeBuildInputs = [ pkgs.cmake pkgs.ninja cuda.cuda_nvcc pkgs.patchelf ];
    NVCC_PREPEND_FLAGS = cudaFlags;
    cmakeFlags = [
      "-DBUILD_SHARED_LIBS=ON"
      "-DGGML_CPU=ON"
      "-DGGML_NATIVE=OFF"
      "-DGGML_CCACHE=OFF"
      "-DGGML_CUDA=ON"
      "-DGGML_CUDA_GRAPHS=ON"
      "-DGGML_CUDA_NCCL=OFF"
      "-DCMAKE_CUDA_ARCHITECTURES=86-real"
      "-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared"
      "-DCUDAToolkit_ROOT=${cuda.cuda_nvcc}"
      "-DCMAKE_LIBRARY_PATH=${cuda.cuda_cudart}/lib;${cuda.libcublas.lib}/lib;${cuda.cuda_cudart}/lib/stubs"
      "-DLLAMA_BUILD_TESTS=OFF"
      "-DLLAMA_BUILD_EXAMPLES=OFF"
      "-DLLAMA_BUILD_SERVER=ON"
      "-DLLAMA_BUILD_TOOLS=ON"
      "-DLLAMA_OPENSSL=OFF"
      "-DLLAMA_CURL=OFF"
    ];
    buildPhase = "cmake --build . --parallel 6 --target llama-server llama-cli";
    installPhase = ''
      mkdir -p $out/bin $out/lib
      cp -a bin/llama-server bin/llama-cli $out/bin/
      cp -a bin/*.so* $out/lib/
      for f in $out/bin/* $out/lib/*.so*; do
        [ -f "$f" ] && [ ! -L "$f" ] || continue
        rpath=$(patchelf --print-rpath "$f" 2>/dev/null | tr : '\n' | grep -v '/stubs$' | paste -sd: || true)
        patchelf --set-rpath "$out/lib:/run/opengl-driver/lib:$rpath" "$f" 2>/dev/null || true
      done
      install -Dm644 $src/LICENSE $out/share/licenses/llama.cpp/LICENSE
    '';
  };

  mkServer = name: engine: launcher: pkgs.runCommand "ram-${name}" {
    nativeBuildInputs = [ pkgs.makeWrapper ];
    meta.mainProgram = "ram-${name}";
  } ''
    mkdir -p $out/bin
    ln -s ${engine}/bin/llama-server $out/bin/llama-server
    ln -s ${engine}/bin/llama-cli $out/bin/llama-cli
    wrapProgram $out/bin/llama-server --prefix LD_LIBRARY_PATH : /run/opengl-driver/lib
    wrapProgram $out/bin/llama-cli --prefix LD_LIBRARY_PATH : /run/opengl-driver/lib
    install -m755 ${launcher} $out/bin/ram-${name}
    install -m644 ${../tools/vram.sh} $out/bin/vram.sh
    substitute ${../tools/model-lock.sh} $out/bin/model-lock.sh --replace-fail 'flock -n' '${pkgs.util-linux}/bin/flock -n'
  '';
}
