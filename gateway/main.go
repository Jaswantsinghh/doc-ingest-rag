// doc-ingest-rag gRPC gateway (Go).
//
// This is the service edge that other backends call. LEARN.md steps 4-5:
//  1. generate pb/ from ../proto/ingest.proto
//  2. implement the server methods to proxy to the Python core (REST on :8000,
//     or a native gRPC core later)
//  3. add the concurrency + resilience pieces interviewers probe:
//     - goroutine per request (grpc gives you this)
//     - context deadlines propagated to the core call
//     - a token-bucket rate limiter
//
// The skeleton below compiles once grpc is added and the pb stubs are generated.
package main

import (
	"context"
	"log"
	"net"
	"time"
)

// rateLimiter is a minimal token bucket. Fill it in (step 5) with a refill
// goroutine and a buffered channel of tokens.
type rateLimiter struct {
	tokens chan struct{}
}

func newRateLimiter(perSecond int) *rateLimiter {
	rl := &rateLimiter{tokens: make(chan struct{}, perSecond)}
	go func() {
		t := time.NewTicker(time.Second / time.Duration(perSecond))
		defer t.Stop()
		for range t.C {
			select {
			case rl.tokens <- struct{}{}:
			default:
			}
		}
	}()
	return rl
}

func (rl *rateLimiter) allow(ctx context.Context) bool {
	select {
	case <-rl.tokens:
		return true
	case <-ctx.Done():
		return false
	}
}

func main() {
	lis, err := net.Listen("tcp", ":50051")
	if err != nil {
		log.Fatalf("listen: %v", err)
	}
	log.Printf("gateway listening on :50051 (skeleton, see LEARN.md step 4-5)")

	// TODO step 4: register the generated DocIngest service on a grpc.Server and
	// serve it on lis. For now the listener holds the port so the container stays up.
	defer lis.Close()
	select {}
}
