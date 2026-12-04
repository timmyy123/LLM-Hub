import Dflat
import FlatBuffers
import Foundation
import SQLite3
import SQLiteDflat

// MARK - SQLiteValue for Enumerations

// MARK - Serializer

extension PeerConnectionId: FlatBuffersEncodable {
  public func to(flatBufferBuilder: inout FlatBufferBuilder) -> Offset {
    let __id = flatBufferBuilder.create(string: self.id)
    let __updatedAt = self.updatedAt.map { flatBufferBuilder.create(string: $0) } ?? Offset()
    let start = zzz_DflatGen_PeerConnectionId.startPeerConnectionId(&flatBufferBuilder)
    zzz_DflatGen_PeerConnectionId.add(id: __id, &flatBufferBuilder)
    zzz_DflatGen_PeerConnectionId.add(updatedAt: __updatedAt, &flatBufferBuilder)
    return zzz_DflatGen_PeerConnectionId.endPeerConnectionId(&flatBufferBuilder, start: start)
  }
}

extension Optional where Wrapped == PeerConnectionId {
  func to(flatBufferBuilder: inout FlatBufferBuilder) -> Offset {
    self.map { $0.to(flatBufferBuilder: &flatBufferBuilder) } ?? Offset()
  }
}

extension PeerConnectionId {
  public func toData() -> Data {
    var fbb = FlatBufferBuilder()
    let offset = to(flatBufferBuilder: &fbb)
    fbb.finish(offset: offset)
    return fbb.data
  }
}

// MARK - ChangeRequest

public final class PeerConnectionIdChangeRequest: Dflat.ChangeRequest {
  private var _o: PeerConnectionId?
  public typealias Element = PeerConnectionId
  public var _type: ChangeRequestType
  public var _rowid: Int64
  public var id: String
  public var updatedAt: String?
  private init(type _type: ChangeRequestType) {
    _o = nil
    self._type = _type
    _rowid = -1
    id = ""
    updatedAt = nil
  }
  private init(type _type: ChangeRequestType, _ _o: PeerConnectionId) {
    self._o = _o
    self._type = _type
    _rowid = _o._rowid
    id = _o.id
    updatedAt = _o.updatedAt
  }
  public static func changeRequest(_ o: PeerConnectionId) -> PeerConnectionIdChangeRequest? {
    let transactionContext = SQLiteTransactionContext.current!
    let key: SQLiteObjectKey = o._rowid >= 0 ? .rowid(o._rowid) : .primaryKey([o.id])
    let u = transactionContext.objectRepository.object(
      transactionContext.connection, ofType: PeerConnectionId.self, for: key)
    return u.map { PeerConnectionIdChangeRequest(type: .update, $0) }
  }
  public static func upsertRequest(_ o: PeerConnectionId) -> PeerConnectionIdChangeRequest {
    let transactionContext = SQLiteTransactionContext.current!
    let key: SQLiteObjectKey = o._rowid >= 0 ? .rowid(o._rowid) : .primaryKey([o.id])
    guard
      let u = transactionContext.objectRepository.object(
        transactionContext.connection, ofType: PeerConnectionId.self, for: key)
    else {
      return Self.creationRequest(o)
    }
    let changeRequest = PeerConnectionIdChangeRequest(type: .update, o)
    changeRequest._o = u
    changeRequest._rowid = u._rowid
    return changeRequest
  }
  public static func creationRequest(_ o: PeerConnectionId) -> PeerConnectionIdChangeRequest {
    let creationRequest = PeerConnectionIdChangeRequest(type: .creation, o)
    creationRequest._rowid = -1
    return creationRequest
  }
  public static func creationRequest() -> PeerConnectionIdChangeRequest {
    return PeerConnectionIdChangeRequest(type: .creation)
  }
  public static func deletionRequest(_ o: PeerConnectionId) -> PeerConnectionIdChangeRequest? {
    let transactionContext = SQLiteTransactionContext.current!
    let key: SQLiteObjectKey = o._rowid >= 0 ? .rowid(o._rowid) : .primaryKey([o.id])
    let u = transactionContext.objectRepository.object(
      transactionContext.connection, ofType: PeerConnectionId.self, for: key)
    return u.map { PeerConnectionIdChangeRequest(type: .deletion, $0) }
  }
  var _atom: PeerConnectionId {
    let atom = PeerConnectionId(id: id, updatedAt: updatedAt)
    atom._rowid = _rowid
    return atom
  }
  public func commit(_ toolbox: PersistenceToolbox) -> UpdatedObject? {
    guard let toolbox = toolbox as? SQLitePersistenceToolbox else { return nil }
    switch _type {
    case .creation:
      guard
        let insert = toolbox.connection.prepareStaticStatement(
          "INSERT INTO peerconnectionid_v1 (__pk0, p) VALUES (?1, ?2)")
      else { return nil }
      id.bindSQLite(insert, parameterId: 1)
      let atom = self._atom
      toolbox.flatBufferBuilder.clear()
      let offset = atom.to(flatBufferBuilder: &toolbox.flatBufferBuilder)
      toolbox.flatBufferBuilder.finish(offset: offset)
      let byteBuffer = toolbox.flatBufferBuilder.buffer
      let SQLITE_STATIC = unsafeBitCast(
        OpaquePointer(bitPattern: 0), to: sqlite3_destructor_type.self)
      let inserted = byteBuffer.withUnsafeBytes { buffer -> Bool in
        let memory = buffer.baseAddress!.advanced(by: byteBuffer.reader)
        sqlite3_bind_blob(insert, 2, memory, Int32(byteBuffer.size), SQLITE_STATIC)
        return SQLITE_DONE == sqlite3_step(insert)
      }
      guard inserted else { return nil }
      _rowid = sqlite3_last_insert_rowid(toolbox.connection.sqlite)
      _type = .none
      atom._rowid = _rowid
      return .inserted(atom)
    case .update:
      guard let o = _o else { return nil }
      let atom = self._atom
      guard atom != o else {
        _type = .none
        return .identity(atom)
      }
      guard
        let update = toolbox.connection.prepareStaticStatement(
          "REPLACE INTO peerconnectionid_v1 (__pk0, p, rowid) VALUES (?1, ?2, ?3)")
      else { return nil }
      id.bindSQLite(update, parameterId: 1)
      toolbox.flatBufferBuilder.clear()
      let offset = atom.to(flatBufferBuilder: &toolbox.flatBufferBuilder)
      toolbox.flatBufferBuilder.finish(offset: offset)
      let byteBuffer = toolbox.flatBufferBuilder.buffer
      let SQLITE_STATIC = unsafeBitCast(
        OpaquePointer(bitPattern: 0), to: sqlite3_destructor_type.self)
      let updated = byteBuffer.withUnsafeBytes { buffer -> Bool in
        let memory = buffer.baseAddress!.advanced(by: byteBuffer.reader)
        sqlite3_bind_blob(update, 2, memory, Int32(byteBuffer.size), SQLITE_STATIC)
        _rowid.bindSQLite(update, parameterId: 3)
        return SQLITE_DONE == sqlite3_step(update)
      }
      guard updated else { return nil }
      _type = .none
      return .updated(atom)
    case .deletion:
      guard
        let deletion = toolbox.connection.prepareStaticStatement(
          "DELETE FROM peerconnectionid_v1 WHERE rowid=?1")
      else { return nil }
      _rowid.bindSQLite(deletion, parameterId: 1)
      guard SQLITE_DONE == sqlite3_step(deletion) else { return nil }
      _type = .none
      return .deleted(_rowid)
    case .none:
      preconditionFailure()
    }
  }
}
