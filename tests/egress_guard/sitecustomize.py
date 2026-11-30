"""Block external Python networking in the setup verification processes."""

import ipaddress
import socket


def deny(*args, **kwargs):
    raise AssertionError("External Python network access is disabled in setup tests")


def local_host(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_socket_address(sock, address):
    if getattr(socket, "AF_UNIX", None) == sock.family:
        return
    if not isinstance(address, tuple) or not local_host(address[0]):
        deny()


def guard_connect(method):
    def connect(sock, address):
        check_socket_address(sock, address)
        return method(sock, address)

    return connect


def guard_sendto(method):
    def sendto(sock, data, *args):
        check_socket_address(sock, args[-1])
        return method(sock, data, *args)

    return sendto


_getaddrinfo = socket.getaddrinfo


def guarded_getaddrinfo(host, *args, **kwargs):
    if not local_host(host):
        deny()
    return _getaddrinfo(host, *args, **kwargs)


socket.socket.connect = guard_connect(socket.socket.connect)
socket.socket.connect_ex = guard_connect(socket.socket.connect_ex)
socket.socket.sendto = guard_sendto(socket.socket.sendto)
socket.getaddrinfo = guarded_getaddrinfo
socket.gethostbyname = deny
socket.gethostbyname_ex = deny
socket.gethostbyaddr = deny
socket.getnameinfo = deny
