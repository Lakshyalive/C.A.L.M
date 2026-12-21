"""Browser boundary for the loopback UI. Local processes are still trusted."""


def allowed_socket(host, origin, port):
    return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and origin == f"http://{host}"
