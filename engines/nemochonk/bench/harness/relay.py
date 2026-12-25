"""relay.py listen-unix PATH PORT | listen-tcp PORT PATH: join a loopback port and a unix socket across a network sandbox."""
import socket, sys, threading
def pipe(a, b):
    try:
        while d := a.recv(65536): b.sendall(d)
    except OSError: pass
    for s, h in ((b, socket.SHUT_WR), (a, socket.SHUT_RD)):
        try: s.shutdown(h)
        except OSError: pass
def serve(listener, dial):
    while True:
        c, _ = listener.accept()
        try: u = dial()
        except OSError: c.close(); continue
        for x, y in ((c, u), (u, c)): threading.Thread(target=pipe, args=(x, y), daemon=True).start()
if __name__ == "__main__":
    mode, a, b = sys.argv[1:4]
    if mode == "listen-unix":
        l = socket.socket(socket.AF_UNIX); l.bind(a); l.listen(16); serve(l, lambda: socket.create_connection(("127.0.0.1", int(b))))
    l = socket.socket(); l.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); l.bind(("127.0.0.1", int(a))); l.listen(16)
    def dial():
        s = socket.socket(socket.AF_UNIX); s.connect(b); return s
    serve(l, dial)
