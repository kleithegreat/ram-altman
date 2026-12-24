# Cascade 3 on the unmodified upstream engine. See README.md.
{ upstream }:
let
  server = upstream.mkServer "cascade" upstream.engine ./serve;
in {
  packages.server-cascade = server;
  apps.cascade = {
    type = "app";
    program = "${server}/bin/ram-cascade";
    meta.description = "Experimental Cascade 3 agent API on stock llama.cpp";
  };
  checks = { };
}
