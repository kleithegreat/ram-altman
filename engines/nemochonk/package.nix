# The tuned NemoChonk engine: upstream llama.cpp + src/ + patches/. See README.md.
{ pkgs, upstream, python-tests }:
let
  inherit (pkgs) lib;
  # Llama Chat from the same revision; the server build embeds it.
  ui = pkgs.stdenv.mkDerivation {
    name = "llama-chat-${upstream.engine.version}";
    src = "${upstream.engine.src}/ui";
    sourceRoot = "ui/apps/chat";
    nativeBuildInputs = [ pkgs.nodejs_latest pkgs.importNpmLock.linkNodeModulesHook ];
    npmDeps = pkgs.importNpmLock.buildNodeModules {
      npmRoot = "${upstream.engine.src}/ui/apps/chat";
      nodejs = pkgs.nodejs_latest;
    };
    installPhase = "LLAMA_UI_OUT_DIR=$out npm run build --offline";
  };
  # Every patch in name order, without fuzz, so a stale one fails here rather than in a 10-minute build.
  source = pkgs.runCommand "nemochonk-source" { } ''
    cp -r ${upstream.engine.src} $out
    chmod -R u+w $out
    for patch in ${./patches}/*.patch; do patch -F0 -p1 -d $out < "$patch"; done
    cp ${./src}/* $out/src/
    if find $out -name '*.orig' -o -name '*.rej' | grep .; then exit 1; fi
  '';
  engine = upstream.engine.overrideAttrs {
    name = "llama-nemochonk";
    src = source;
    postPatch = "cp -r --no-preserve=mode ${ui} ui/apps/chat/dist";
  };
  server = upstream.mkServer "nemochonk" engine ./serve;
in {
  packages = { server-nemochonk = server; nemochonk-source = source; };
  apps.nemochonk = {
    type = "app";
    program = lib.getExe server;
    meta.description = "NemoChonk server, 64K context (205K with --long)";
  };
  checks = { nemochonk-source = source; nemochonk = python-tests "engines/nemochonk/dev"; };
}
