{
  description = "Qwen4 inference experiments for Rocket Lake and GA102";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      cuda = pkgs.cudaPackages;
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          llama-cpp python3 gnumake ninja cmake
          cuda.cuda_nvcc cuda.cuda_cudart cuda.cuda_crt cuda.cccl
        ];
        LLAMA_ROOT = "${pkgs.llama-cpp}";
        LLAMA_SRC = "${pkgs.llama-cpp.src}";
        CUDA_RT = "${cuda.cuda_cudart}";
        shellHook = ''
          export LD_LIBRARY_PATH=/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
        '';
      };
    };
}
