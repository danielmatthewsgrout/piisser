package security

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"errors"
)

var errDigesterClosed = errors.New("digester closed")

type Digester struct {
	key []byte
}

func NewDigester(key []byte) (*Digester, error) {
	if len(key) < 32 {
		return nil, errors.New("key must be at least 32 bytes")
	}
	copied := make([]byte, len(key))
	copy(copied, key)
	return &Digester{key: copied}, nil
}

func (d *Digester) Sum(data []byte) string {
	if d == nil || d.key == nil {
		panic(errDigesterClosed)
	}
	mac := hmac.New(sha256.New, d.key)
	_, _ = mac.Write(data)
	return hex.EncodeToString(mac.Sum(nil))
}

func (d *Digester) Close() {
	if d == nil {
		return
	}
	Clear(d.key)
	d.key = nil
}

func Clear(data []byte) {
	clear(data)
}
