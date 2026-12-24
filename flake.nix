{
  description = "Local long-context LLM serving on an RTX 3080: NemoChonk, Cascade 3 and the retired Qwen4 engine";
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    llama-upstream = {
      url = "github:ggml-org/llama.cpp/e251ff1fd3fb062bd2c7dda9d0c228039f1b06b8";
      flake = false;
    };
  };
  # Each engine's package.nix returns { packages, apps, checks }; everything they share is here or in nix/.
  outputs = { self, nixpkgs, llama-upstream, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      inherit (pkgs) lib;
      cuda = pkgs.cudaPackages;
      cudaFlags = builtins.concatStringsSep " " [
        "-I${cuda.cuda_cudart}/include" "-I${cuda.cuda_crt}/include"
        "-I${cuda.cuda_nvml_dev.include}/include" "-I${cuda.libcublas.include}/include"
        "-L${cuda.cuda_cudart}/lib"
      ];

      upstream = import ./nix/upstream.nix { inherit pkgs cuda cudaFlags; source = llama-upstream; };
      engines = [
        (import ./engines/nemochonk/package.nix { inherit pkgs upstream; })
        (import ./engines/cascade/package.nix { inherit upstream; })
        (import ./engines/qwen4/package.nix { inherit pkgs cuda cudaFlags python-tests; })
      ];
      collect = kind: lib.mergeAttrsList (map (engine: engine.${kind}) engines);

      # Offline tests import bench/, tools/ and engines/ from the repository root.
      python-tests = tests: pkgs.runCommand "ram-tests" {
        nativeBuildInputs = [ pkgs.python3 ];
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.fileFilter (f: f.hasExt "py" || f.hasExt "sh" || f.hasExt "json") ./.;
        };
      } ''
        cd $src
        python3 -B -m unittest discover -s ${tests}
        touch $out
      '';
      hardware = pkgs.runCommandCC "ram-hardware" {
        nativeBuildInputs = [ cuda.cuda_nvcc pkgs.makeWrapper ];
        NVCC_PREPEND_FLAGS = cudaFlags;
      } ''
        mkdir -p $out/bin
        nvcc -std=c++17 -O3 -arch=sm_86 ${./bench/hardware.cu} -o $out/bin/ram-hardware
        wrapProgram $out/bin/ram-hardware --prefix LD_LIBRARY_PATH : /run/opengl-driver/lib
      '';
    in {
      packages.${system} = { inherit hardware; llama-upstream = upstream.engine; } // collect "packages";
      apps.${system} = collect "apps" // { default = self.apps.${system}.nemochonk; };
      checks.${system} = { tools = python-tests "tests"; } // collect "checks";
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
