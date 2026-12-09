// Minimal stand-in for the XCTest assertions SwiftEval's tests use, so a test file runs as a plain top-level program.
// Any failed assertion (or error thrown inside one) is counted; the harness requires exit 0 plus the PASS marker.

nonisolated(unsafe) var __swiftevalFailures = 0

func __swiftevalFail(_ what: String, _ message: String, _ line: UInt) {
    __swiftevalFailures += 1
    print("__SWIFTEVAL_ASSERT_FAILED__ line \(line): \(what) \(message)")
}

func XCTFail(_ message: String = "", file: StaticString = #filePath, line: UInt = #line) {
    __swiftevalFail("XCTFail", message, line)
}

func XCTAssertTrue(_ expression: @autoclosure () throws -> Bool, _ message: @autoclosure () -> String = "",
                   file: StaticString = #filePath, line: UInt = #line) {
    do { if try !expression() { __swiftevalFail("XCTAssertTrue", message(), line) } }
    catch { __swiftevalFail("XCTAssertTrue threw \(error)", message(), line) }
}

func XCTAssertFalse(_ expression: @autoclosure () throws -> Bool, _ message: @autoclosure () -> String = "",
                    file: StaticString = #filePath, line: UInt = #line) {
    do { if try expression() { __swiftevalFail("XCTAssertFalse", message(), line) } }
    catch { __swiftevalFail("XCTAssertFalse threw \(error)", message(), line) }
}

func XCTAssertEqual<T: Equatable>(_ expression1: @autoclosure () throws -> T, _ expression2: @autoclosure () throws -> T,
                                  _ message: @autoclosure () -> String = "",
                                  file: StaticString = #filePath, line: UInt = #line) {
    do {
        let a = try expression1(), b = try expression2()
        if a != b { __swiftevalFail("XCTAssertEqual (\(a)) != (\(b))", message(), line) }
    } catch { __swiftevalFail("XCTAssertEqual threw \(error)", message(), line) }
}

func XCTAssertEqual<T: FloatingPoint>(_ expression1: @autoclosure () throws -> T, _ expression2: @autoclosure () throws -> T,
                                      accuracy: T, _ message: @autoclosure () -> String = "",
                                      file: StaticString = #filePath, line: UInt = #line) {
    do {
        let a = try expression1(), b = try expression2()
        if !(abs(a - b) <= accuracy) { __swiftevalFail("XCTAssertEqual (\(a)) != (\(b)) ±\(accuracy)", message(), line) }
    } catch { __swiftevalFail("XCTAssertEqual threw \(error)", message(), line) }
}

func XCTAssertNil(_ expression: @autoclosure () throws -> Any?, _ message: @autoclosure () -> String = "",
                  file: StaticString = #filePath, line: UInt = #line) {
    do { if let v = try expression() { __swiftevalFail("XCTAssertNil got \(v)", message(), line) } }
    catch { __swiftevalFail("XCTAssertNil threw \(error)", message(), line) }
}

func XCTAssertNotNil(_ expression: @autoclosure () throws -> Any?, _ message: @autoclosure () -> String = "",
                     file: StaticString = #filePath, line: UInt = #line) {
    do { if try expression() == nil { __swiftevalFail("XCTAssertNotNil", message(), line) } }
    catch { __swiftevalFail("XCTAssertNotNil threw \(error)", message(), line) }
}

func XCTAssertThrowsError<T>(_ expression: @autoclosure () throws -> T, _ message: @autoclosure () -> String = "",
                             file: StaticString = #filePath, line: UInt = #line, _ errorHandler: (Error) -> Void = { _ in }) {
    do { _ = try expression(); __swiftevalFail("XCTAssertThrowsError: no error", message(), line) }
    catch { errorHandler(error) }
}

func XCTAssertNoThrow<T>(_ expression: @autoclosure () throws -> T, _ message: @autoclosure () -> String = "",
                         file: StaticString = #filePath, line: UInt = #line) {
    do { _ = try expression() } catch { __swiftevalFail("XCTAssertNoThrow threw \(error)", message(), line) }
}
