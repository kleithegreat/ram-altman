{
  description = "Local Qwen4 serving and inference benchmarks for Rocket Lake and GA102";
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    llama-upstream = {
      url = "github:ggml-org/llama.cpp/e251ff1fd3fb062bd2c7dda9d0c228039f1b06b8";
      flake = false;
    };
  };
  outputs = { self, nixpkgs, llama-upstream, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      cuda = pkgs.cudaPackages;
      llama = pkgs.llama-cpp;
      cudaFlags = builtins.concatStringsSep " " [
        "-I${cuda.cuda_cudart}/include" "-I${cuda.cuda_crt}/include"
        "-I${cuda.cuda_nvml_dev.include}/include" "-I${cuda.libcublas.include}/include"
        "-L${cuda.cuda_cudart}/lib"
      ];
      compiledBackend = pkgs.stdenv.mkDerivation {
        name = "ggml-cuda-sm86-${llama.version}";
        src = ./engines/qwen4/cuda;
        nativeBuildInputs = [ pkgs.cmake pkgs.ninja cuda.cuda_nvcc ];
        NVCC_PREPEND_FLAGS = cudaFlags;
        cmakeFlags = [
          "-DGGML_SOURCE=${llama.src}/ggml" "-DGGML_BASE=${llama}/lib/libggml-base.so.1"
          "-DBUILD_SHARED_LIBS=ON" "-DGGML_BACKEND_DL=ON" "-DGGML_CPU=OFF"
          "-DGGML_NATIVE=OFF" "-DGGML_CCACHE=OFF" "-DGGML_CUDA=ON"
          "-DGGML_CUDA_GRAPHS=ON" "-DGGML_CUDA_NCCL=OFF"
          "-DCMAKE_CUDA_ARCHITECTURES=86-real" "-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared"
          "-DCUDAToolkit_ROOT=${cuda.cuda_nvcc}"
          "-DCMAKE_LIBRARY_PATH=${cuda.cuda_cudart}/lib;${cuda.libcublas.lib}/lib;${cuda.cuda_cudart}/lib/stubs"
          "-DCMAKE_INSTALL_RPATH=${llama}/lib;${cuda.cuda_cudart}/lib;${cuda.libcublas.lib}/lib;/run/opengl-driver/lib"
        ];
        buildPhase = "cmake --build . --parallel 4 --target ggml-cuda";
        installPhase = "cmake --install . --component plugin";
      };
      tunedBackend = variant: compiledBackend.overrideAttrs (_: {
        name = "ggml-cuda-sm86-${variant}-${llama.version}";
        postPatch = ''
          cp -r ${llama.src}/ggml ggml-src
          chmod u+w ggml-src/src/ggml-cuda
          cp ${./engines/qwen4/kernels/iq3.cuh} ggml-src/src/ggml-cuda/iq3.cuh
          patch -F0 ggml-src/src/ggml-cuda/mmvq.cu < ${./engines/qwen4/kernels/mmvq.patch}
          cmakeFlagsArray+=("-DGGML_SOURCE=$PWD/ggml-src")
        '' + pkgs.lib.optionalString (variant != "iq3") ''
          cp ${./engines/qwen4/kernels/hc.cuh} ggml-src/src/ggml-cuda/hc.cuh
          patch -F0 ggml-src/src/ggml-cuda/fusion.cu < ${./engines/qwen4/kernels/fusion.patch}
        '' + pkgs.lib.optionalString (variant == "routed" || variant == "fused" || variant == "fused2") ''
          cp ${./engines/qwen4/kernels/gate.cuh} ggml-src/src/ggml-cuda/gate.cuh
          cp ${./engines/qwen4/kernels/routed.cuh} ggml-src/src/ggml-cuda/routed.cuh
          cp ${./engines/qwen4/kernels/routed-types.cuh} ggml-src/src/ggml-cuda/routed-types.cuh
          patch -F0 -p0 -d ggml-src/src/ggml-cuda < ${./engines/qwen4/kernels/routed.patch}
        '' + pkgs.lib.optionalString (variant == "fused" || variant == "fused2") ''
          cp ${./engines/qwen4/kernels/fused.cuh} ggml-src/src/ggml-cuda/fused.cuh
          cp ${./engines/qwen4/kernels/fused-kernels.cuh} ggml-src/src/ggml-cuda/fused-kernels.cuh
          patch -F0 ggml-src/src/ggml-cuda/fusion.cu < ${./engines/qwen4/kernels/fused.patch}
        '' + pkgs.lib.optionalString (variant == "fused2") ''
          cp ${./engines/qwen4/kernels/fused2.cuh} ggml-src/src/ggml-cuda/fused2.cuh
          cp ${./engines/qwen4/kernels/fused2-kernels.cuh} ggml-src/src/ggml-cuda/fused2-kernels.cuh
          patch -F0 ggml-src/src/ggml-cuda/fusion.cu < ${./engines/qwen4/kernels/fused2.patch}
        '';
      });
      # Replace the sandbox's link-only driver stub with the running NixOS driver.
      mkBackend = compiled: pkgs.runCommand "ram-sm86" { nativeBuildInputs = [ pkgs.patchelf ]; } ''
        mkdir -p $out/lib
        plugin=$out/lib/ggml-cuda.so
        install -m755 ${compiled}/lib/ggml-cuda.so "$plugin"
        rpath=$(patchelf --print-rpath "$plugin" | tr : '\n' | grep -v '/stubs$' | paste -sd:)
        patchelf --set-rpath "/run/opengl-driver/lib:$rpath" "$plugin"
        install -Dm644 ${llama.src}/LICENSE $out/share/licenses/ggml/LICENSE
      '';
      backend = mkBackend compiledBackend;
      hardware = pkgs.runCommandCC "ram-hardware" {
        nativeBuildInputs = [ cuda.cuda_nvcc pkgs.makeWrapper ];
        NVCC_PREPEND_FLAGS = cudaFlags;
      } ''
        mkdir -p $out/bin
        nvcc -std=c++17 -O3 -arch=sm_86 ${./bench/hardware.cu} -o $out/bin/ram-hardware
        wrapProgram $out/bin/ram-hardware --prefix LD_LIBRARY_PATH : /run/opengl-driver/lib
      '';
      cpu = pkgs.runCommandCC "ram-cpu" { buildInputs = [ llama ]; } ''
        mkdir -p $out/bin
        g++ -std=c++20 -O3 -march=rocketlake -fopenmp -I${./engines/qwen4/src} \
          -isystem ${llama.src}/ggml/src -DLLAMA_PLUGINS='"${llama}/bin"' \
          ${./bench/cpu.cpp} -lggml-base -o $out/bin/ram-cpu
        install -Dm644 ${llama.src}/LICENSE $out/share/licenses/ggml/LICENSE
      '';
      # Keep only the release and scheduling hooks from the pinned server context.
      slot = pkgs.runCommandCC "ram-slot" { buildInputs = [ llama ]; } ''
        patch -F0 -o slot.cpp ${llama.src}/tools/server/server-context.cpp < ${./engines/qwen4/src/slot.patch}
        g++ -std=c++17 -DNDEBUG -O2 -ffunction-sections -fdata-sections \
          -I${llama.src}/tools/server -I${llama.src}/tools/mtmd -I${llama.src}/common \
          -I${llama.src}/vendor -I${llama.src} -c slot.cpp -o slot.o
        ld -r --gc-sections --undefined=_ZN11server_slot7releaseEv \
          --undefined=_ZN19server_context_impl10pre_decodeEv slot.o -o $out
        objcopy --strip-unneeded $out
        nm $out | grep -q ' W _ZN11server_slot7releaseEv$'
      '';
      mkRunner = profile: pkgs.runCommandCC (if profile then "ram-profile" else "ram") {
        buildInputs = [ llama ];
      } ''
        mkdir -p $out/bin
        flags=(-std=c++20 -O3 -march=rocketlake -Wall -Wextra)
        ${pkgs.lib.optionalString profile ''
          flags+=(-DRAM_CUPTI -isystem ${cuda.cuda_cupti.include}/include
            -isystem ${cuda.cuda_cudart}/include -isystem ${cuda.cuda_crt}/include)
        ''}
        g++ "''${flags[@]}" ${./engines/qwen4/src/prepare.cpp} -lggml-base -o $out/bin/prepare-dflash
        g++ "''${flags[@]}" -c \
          -isystem ${llama.src}/common -isystem ${llama.src}/vendor \
          -DLLAMA_PLUGINS='"${llama}/bin"' ${./engines/qwen4/src}/main.cpp -o main.o
        g++ "''${flags[@]}" -c -isystem ${llama.src}/ggml/src ${./engines/qwen4/src}/dot.cpp -o dot.o
        # Interpose only the pinned mmap constructor; leave lazy PLE advice intact.
        substitute ${llama.src}/src/llama-mmap.cpp mmap.cpp \
          --replace-fail 'std::make_unique<impl>(file, prefetch, numa, lazy_ranges)' \
                         'std::make_unique<impl>(file, ram_prefetch(prefetch), numa, lazy_ranges)'
        echo 'extern size_t ram_prefetch(size_t);' > prefetch.h
        g++ "''${flags[@]}" -include cstddef -include prefetch.h -I${llama.src}/src -c mmap.cpp
        patch -F0 -o graph.cpp ${llama.src}/src/models/qwen4exp.cpp < ${./engines/qwen4/src/dflash.patch}
        g++ "''${flags[@]}" -include ${./engines/qwen4/src}/staging.hpp -I${llama.src}/src -I${llama.src}/src/models -c graph.cpp
        # Route expert uploads through src/staging.cpp; only the server also overrides lookup eligibility.
        patch -F0 -o moecache.cpp ${llama.src}/src/llama-moe-cache.cpp < ${./engines/qwen4/src/moe.patch}
        g++ "''${flags[@]}" -DNDEBUG -include ${./engines/qwen4/src}/staging.hpp -I${llama.src}/src -c moecache.cpp
        g++ "''${flags[@]}" -isystem ${llama.src}/ggml/src -c ${./engines/qwen4/src}/staging.cpp -o staging.o
        g++ "''${flags[@]}" -isystem ${llama.src}/ggml/src -c ${./engines/qwen4/src}/loan.cpp -o loan.o
        echo '{ global: _ZN10llama_mmapC1E*; _ZN20llama_model_qwen4exp5graphC1E*; _ZN15llama_moe_cache4impl4copyE*; ggml_vec_dot_iq3_s_q8_K; local: *; };' > exports.map
        libs=(mmap.o graph.o moecache.o staging.o loan.o -Wl,--version-script=exports.map -lllama-common -lllama -lggml -lggml-base)
        ${pkgs.lib.optionalString profile ''
          libs+=(-L${cuda.cuda_cupti.lib}/lib -lcupti)
        ''}
        g++ main.o "''${libs[@]}" -o $out/bin/ram
        g++ main.o dot.o "''${libs[@]}" -Wl,--export-dynamic-symbol=ggml_vec_dot_iq3_s_q8_K -o $out/bin/ram-vnni
        ${pkgs.lib.optionalString (!profile) ''
          g++ "''${flags[@]}" -I${./engines/qwen4/src} -isystem ${llama.src}/ggml/src \
            ${./tests/async_moe.cpp} staging.o loan.o -lggml-base -o test-async
          g++ "''${flags[@]}" -I${./engines/qwen4/src} -isystem ${llama.src}/ggml/src \
            ${./tests/loan.cpp} loan.o -lggml-base -o test-loan
          ./test-loan
          ./test-async 0
          RAM_ASYNC_MOE=0 ./test-async 0
          RAM_ASYNC_MOE=1 RAM_STAGING_MIB=0 ./test-async 0
          RAM_ASYNC_MOE=1 RAM_STAGING_MIB=4 ./test-async 4
          RAM_ASYNC_MOE=1 ./test-async 16
          RAM_ASYNC_MOE=1 RAM_ASYNC_DIRECT=1 ./test-async direct
          if RAM_ASYNC_MOE=01 ./test-async 0 2>err; then exit 1; fi
          grep -q 'RAM_ASYNC_MOE must be 0 or 1' err
          if RAM_ASYNC_MOE=1 RAM_ASYNC_DIRECT=01 ./test-async 0 2>err; then exit 1; fi
          grep -q 'RAM_ASYNC_DIRECT must be 0 or 1' err
          sed -i 's/local: /ggml_gallocr_alloc_graph; ggml_gallocr_reserve_n; _ZNK15llama_moe_cache12build_lookupE*; _ZN11server_slot7releaseEv; _ZN19server_context_impl10pre_decodeEv; local: /' exports.map
          g++ "''${flags[@]}" -isystem ${llama.src}/common -isystem ${llama.src}/vendor \
            -DLLAMA_PLUGINS='"${llama}/bin"' ${./engines/qwen4/src}/server.cpp ${slot} -lllama-server-impl -lmtmd \
            -Wl,--export-dynamic-symbol=_ZN11server_slot7releaseEv,--export-dynamic-symbol=_ZN19server_context_impl10pre_decodeEv \
            -Wl,--export-dynamic-symbol=ggml_gallocr_alloc_graph,--export-dynamic-symbol=ggml_gallocr_reserve_n \
            "''${libs[@]}" -o $out/bin/ram-http
          nm -D $out/bin/ram-http | grep -q ' W _ZN11server_slot7releaseEv$'
          nm -D $out/bin/ram-http | grep -q ' W _ZN19server_context_impl10pre_decodeEv$'
        ''}
        install -m755 ${./tools/qwen} $out/bin/qwen
        install -m644 ${./tools/model-paths.sh} $out/bin/model-paths.sh
        install -Dm644 ${llama.src}/LICENSE $out/share/licenses/ggml/LICENSE
      '';
      runner = mkRunner false;
      scratch = pkgs.runCommandCC "ram-scratch-probe" { buildInputs = [ llama ]; } ''
        mkdir -p $out/lib
        patch -F0 -o trim.c ${llama.src}/ggml/src/ggml-alloc.c < ${./bench/trim.patch}
        patch -F0 -o scratch.c trim.c < ${./bench/scratch.patch}
        # Reuse the allocator's four private hash functions, which libggml-base hides.
        sed -n '/^struct ggml_hash_set ggml_hash_set_new(/,/^struct hash_map {/p' ${llama.src}/ggml/src/ggml.c \
          | sed '$d;s/GGML_MALLOC/malloc/g;s/GGML_CALLOC/calloc/g;s/GGML_FREE/free/g' > hash.inc
        echo '{ global: ggml_gallocr_*; local: *; };' > exports.map
        for name in scratch trim; do
          cat hash.inc >> "$name.c"
          gcc -std=c11 -DNDEBUG -O2 -fPIC -shared -isystem ${llama.src}/ggml/src "$name.c" \
            -Wl,--version-script=exports.map,-z,defs -lggml-base -o "$out/lib/$name.so"
        done
      '';
      cache-replay = pkgs.runCommandCC "ram-cache-replay" { buildInputs = [ llama ]; } ''
        mkdir -p $out/bin
        sed -n '/^struct moe_cache_lru {/,/^};/p' ${llama.src}/src/llama-moe-cache.cpp > policy.inc
        substituteInPlace policy.inc \
          --replace-fail 'int class_of(int32_t key) const {' 'float half_life = 128;
            int class_of(int32_t key) const { if (!half_life) return 0;' \
          --replace-fail 'last_use[key])/crf_half_life' 'last_use[key])/std::max(1.f, half_life)'
        g++ -std=c++20 -Wall -Wextra -O3 -I. ${./bench/cache_replay.cpp} -lggml-base -o $out/bin/cache-replay
      '';
      kv-growth = pkgs.runCommandCC "ram-kv-growth" { buildInputs = [ llama ]; } ''
        mkdir -p $out/lib
        g++ -std=c++20 -Wall -Wextra -O2 -fPIC -shared -isystem ${llama.src}/src \
          -isystem ${llama.src}/ggml/src -isystem ${cuda.cuda_cudart}/include -isystem ${cuda.cuda_crt}/include \
          ${./bench}/kv_growth.cpp -lllama -lggml-base -L${cuda.cuda_cudart}/lib -lcudart \
          -L${cuda.cuda_cudart}/lib/stubs -lcuda -Wl,-z,defs -o $out/lib/growth.so
        patchelf --replace-needed libcuda.so.1 /run/opengl-driver/lib/libcuda.so.1 $out/lib/growth.so
      '';
      probe = pkgs.runCommandCC "ram-http-probe" { buildInputs = [ llama ]; } ''
        mkdir -p $out/lib
        flags=(-std=c++20 -Wall -Wextra -O2 -isystem ${llama.src}/src -isystem ${llama.src}/ggml/src)
        cp ${./bench/bulk_weight.hpp} bulk_weight.hpp
        cp ${./bench/bulk_stage.hpp} bulk_stage.hpp
        g++ "''${flags[@]}" -I. -fPIC -shared ${./bench/http_probe.cpp} -lllama -lggml-base -o $out/lib/probe.so
        g++ "''${flags[@]}" -I. -fPIC -shared ${./bench/bulk_stage.cpp} -lllama -lggml-base -Wl,-z,defs -o $out/lib/pinned.so
        g++ "''${flags[@]}" -I. ${./tests/bulk_stage.cpp} -lggml-base -o test-bulk
        ./test-bulk
      '';
      trace = pkgs.runCommandCC "ram-http-trace" { buildInputs = [ llama ]; } ''
        mkdir -p $out/lib
        g++ -std=c++20 -Wall -Wextra -O2 -fPIC -shared -DRAM_CUPTI \
          -isystem ${llama.src}/src -isystem ${llama.src}/ggml/src -isystem ${llama.src}/vendor -I${./engines/qwen4/src} \
          -isystem ${cuda.cuda_cupti.include}/include -isystem ${cuda.cuda_cudart}/include \
          -isystem ${cuda.cuda_crt}/include -L${cuda.cuda_cupti.lib}/lib \
          ${./bench}/http_probe.cpp -lllama -lggml-base -lcupti -o $out/lib/trace.so
      '';
      mkServer = plugin: pkgs.runCommand "ram-server" {
        nativeBuildInputs = [ pkgs.makeWrapper ];
        meta.mainProgram = "ram-server";
      } ''
        mkdir -p $out/bin
        ln -s ${runner}/bin/ram-http $out/bin/ram-http
        ln -s ${runner}/bin/model-paths.sh $out/bin/model-paths.sh
        install -m755 ${./tools/serve} $out/bin/ram-server
        wrapProgram $out/bin/ram-server --set-default GGML_BACKEND_PATH ${plugin}/lib/ggml-cuda.so
      '';
      # Separate upstream llama.cpp build (SM86 CUDA) for NemoChonk; leaves Qwen4 v1.1.1 untouched.
      llamaUpstream = pkgs.stdenv.mkDerivation {
        pname = "llama-cpp-upstream-sm86";
        version = "e251ff1f";
        src = llama-upstream;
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
      # Llama Chat from the same revision; the server build embeds it.
      uiNemochonk = pkgs.stdenv.mkDerivation {
        name = "llama-chat-e251ff1f";
        src = "${llama-upstream}/ui";
        sourceRoot = "ui/apps/chat";
        nativeBuildInputs = [ pkgs.nodejs_latest pkgs.importNpmLock.linkNodeModulesHook ];
        npmDeps = pkgs.importNpmLock.buildNodeModules {
          npmRoot = "${llama-upstream}/ui/apps/chat";
          nodejs = pkgs.nodejs_latest;
        };
        installPhase = "LLAMA_UI_OUT_DIR=$out npm run build --offline";
      };
      # Expert pool, early routing, prefetch and kernels. See docs/nemochonk-tuning.md.
      llamaNemochonk = llamaUpstream.overrideAttrs (_: {
        name = "llama-nemochonk";
        patches = [ ./engines/nemochonk/engine.patch ];
        postPatch = "cp -r --no-preserve=mode ${uiNemochonk} ui/apps/chat/dist";
      });
      mkUpstreamServer = name: engine: launcher: pkgs.runCommand "ram-${name}" {
        nativeBuildInputs = [ pkgs.makeWrapper ];
        meta.mainProgram = "ram-${name}";
      } ''
        mkdir -p $out/bin
        ln -s ${engine}/bin/llama-server $out/bin/llama-server
        ln -s ${engine}/bin/llama-cli $out/bin/llama-cli
        wrapProgram $out/bin/llama-server --prefix LD_LIBRARY_PATH : /run/opengl-driver/lib
        wrapProgram $out/bin/llama-cli --prefix LD_LIBRARY_PATH : /run/opengl-driver/lib
        install -m755 ${launcher} $out/bin/ram-${name}
        install -m644 ${./tools/vram.sh} $out/bin/vram.sh
        substitute ${./tools/model-lock.sh} $out/bin/model-lock.sh --replace-fail 'flock -n' '${pkgs.util-linux}/bin/flock -n'
      '';
      serverNemochonk = mkUpstreamServer "nemochonk" llamaNemochonk ./tools/serve-nemochonk;
      serverCascade = mkUpstreamServer "cascade" llamaUpstream ./tools/serve-cascade;
    in {
      packages.${system} = rec {
        inherit hardware backend cpu probe trace scratch kv-growth cache-replay;
        backend-fused2 = mkBackend (tunedBackend "fused2");
        backend-sparse = mkBackend ((tunedBackend "fused2").overrideAttrs (old: {
          name = "ggml-cuda-sm86-sparse-${llama.version}";
          postPatch = old.postPatch + ''
            cp ${./engines/qwen4/kernels/pooled.cuh} ggml-src/src/ggml-cuda/pooled.cuh
            patch -F0 -p0 -d ggml-src/src/ggml-cuda < ${./engines/qwen4/kernels/sparse-vec.patch}
          '';
        }));
        server = mkServer backend;
        server-fused2 = mkServer backend-fused2;
        server-sparse = mkServer backend-sparse;
        llama-upstream = llamaUpstream;
        server-nemochonk = serverNemochonk;
        server-cascade = serverCascade;
        default = runner;
        profile = mkRunner true;
      };
      apps.${system} = builtins.mapAttrs (preset: description: {
        type = "app";
        program = toString (pkgs.writeShellScript "ram-${preset}" ''
          RAM_SERVER=${self.packages.${system}.server-sparse}/bin/ram-server exec ${pkgs.bash}/bin/bash ${./tools/start} ${preset} "$@"
        '');
        meta = { inherit description; };
      }) {
        qwen4 = "Qwen4 server, 64K context (same as chat)";
        chat = "Qwen4 server, 64K context";
        agent = "Qwen4 server for coding agents, 64K context";
        long = "Qwen4 server for long documents, 221K context";
        max = "Qwen4 server with the largest context that fits, slower";
      } // {
        default = self.apps.${system}.nemochonk;
        cascade = {
          type = "app";
          program = "${serverCascade}/bin/ram-cascade";
          meta.description = "Experimental Cascade 3 agent API on stock llama.cpp";
        };
        nemochonk = {
          type = "app";
          program = "${serverNemochonk}/bin/ram-nemochonk";
          meta.description = "NemoChonk server, 64K context (205K with --long)";
        };
      };
      checks.${system} = {
        inherit runner cpu scratch cache-replay probe;
        tools = pkgs.runCommand "ram-tests" {
          nativeBuildInputs = [ pkgs.python3 ];
        } ''
          cp -r ${./tools} tools
          cp -r ${./tests} tests
          mkdir bench
          cp ${./bench}/{harness,idle,gpu_meter,repo_session,turn_cases,repair_cases,check_turns,agent_report,hc_import_diag,long_agent,serve_memory,long_decode,long_logits,pool_report,phase_report,prefill_report,residency,scratch_report,wave_summary}.py bench/
          python3 -B -m unittest discover -s tests
          touch $out
        '';
      };
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          llama-cpp python3 ninja cmake fio bubblewrap
          cuda.cuda_nvcc cuda.cuda_cudart cuda.cuda_crt cuda.cccl
        ];
        LLAMA_ROOT = "${pkgs.llama-cpp}";
        LLAMA_SRC = "${pkgs.llama-cpp.src}";
        NVCC_PREPEND_FLAGS = cudaFlags;
        shellHook = ''
          export LD_LIBRARY_PATH=/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
        '';
      };
    };
}
