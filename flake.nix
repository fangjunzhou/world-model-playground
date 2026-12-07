{
  description = "World Model Playground";

  inputs =
    {
      nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
      flake-utils.url = "github:numtide/flake-utils";
    };

  outputs = { self, nixpkgs, flake-utils }:
    with flake-utils.lib;
    eachSystem [
      system.x86_64-linux
      system.aarch64-darwin
    ]
      (system:
        let
          inherit (nixpkgs) lib;
          pkgs = import nixpkgs { inherit system; };
        in
        {
          devShells.default = pkgs.mkShell
            {
              buildInputs = with pkgs; [
                # Python environment.
                python3
                uv
              ];
              shellHook = ''
                world_model_hf_cache="$(git rev-parse --show-toplevel 2>/dev/null || pwd)/.cache/huggingface"
                export HF_HUB_CACHE="$world_model_hf_cache/hub"
                export HF_DATASETS_CACHE="$world_model_hf_cache/datasets"
                export HF_XET_CACHE="$world_model_hf_cache/xet"
                export HF_ASSETS_CACHE="$world_model_hf_cache/assets"
                export HF_MODULES_CACHE="$world_model_hf_cache/modules"
                unset world_model_hf_cache

                # Create the virtual environment if it doesn't exist
                if [ -d .venv ]; then
                  # Activate the virtual environment
                  source .venv/bin/activate
                  # Add .venv/bin to PATH
                  export PATH=$PWD/.venv/bin:$PATH
                else
                  echo "Environment not initialized."
                fi
              '';
            };
        }
      );
}
