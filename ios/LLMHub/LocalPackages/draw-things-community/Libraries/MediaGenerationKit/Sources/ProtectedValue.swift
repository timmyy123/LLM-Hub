import Foundation

/// A value guarded by a lock. Local copy of the helper that used to come from GRPCServer, so the
/// local-only build no longer pulls in gRPC and SwiftNIO.
struct ProtectedValue<T> {
  private var value: T
  private let lock = NSLock()
  init(_ value: T) {
    self.value = value
  }
  mutating func modify(_ body: (inout T) throws -> Void) rethrows {
    lock.lock()
    defer { lock.unlock() }
    try body(&value)
  }
}
