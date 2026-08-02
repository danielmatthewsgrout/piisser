package limits

import (
	"fmt"
	"net"
	"net/netip"
	"strings"
)

type Resolver struct {
	trusted []*net.IPNet
}

func NewResolver(trusted []*net.IPNet) *Resolver {
	return &Resolver{trusted: trusted}
}

func (r *Resolver) Resolve(remoteAddr, forwardedFor string) (netip.Addr, error) {
	host, _, err := net.SplitHostPort(remoteAddr)
	if err != nil {
		return netip.Addr{}, fmt.Errorf("invalid remote address")
	}
	peer, err := parseAddr(host)
	if err != nil {
		return netip.Addr{}, fmt.Errorf("invalid remote address")
	}
	if !r.isTrusted(peer) {
		return peer, nil
	}

	forwardedFor = strings.TrimSpace(forwardedFor)
	if forwardedFor == "" {
		return peer, nil
	}

	parts := strings.Split(forwardedFor, ",")
	addrs := make([]netip.Addr, 0, len(parts))
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			return netip.Addr{}, fmt.Errorf("invalid forwarded address")
		}
		addr, err := parseAddr(part)
		if err != nil {
			return netip.Addr{}, fmt.Errorf("invalid forwarded address")
		}
		addrs = append(addrs, addr)
	}
	if len(addrs) == 0 {
		return peer, nil
	}

	for i := len(addrs) - 1; i >= 0; i-- {
		if !r.isTrusted(addrs[i]) {
			return addrs[i], nil
		}
	}
	return addrs[0], nil
}

func (r *Resolver) isTrusted(addr netip.Addr) bool {
	ip := net.IP(addr.AsSlice())
	for _, network := range r.trusted {
		if network.Contains(ip) {
			return true
		}
	}
	return false
}

func parseAddr(raw string) (netip.Addr, error) {
	addr, err := netip.ParseAddr(raw)
	if err != nil {
		return netip.Addr{}, err
	}
	return addr.Unmap(), nil
}
