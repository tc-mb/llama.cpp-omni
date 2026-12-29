import Darwin
import Foundation

/// Pin the directory while opening or unlinking individual files. Paths returned to callers
/// are for display/handoff only; actual I/O must reopen and validate the file.
struct LocalMediaDirectory {
    let url: URL
    private let directory: FileHandle

    init(_ url: URL) throws {
        guard url.isFileURL else { throw RecordingStorageError.invalidFilename }
        let fd = open(url.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else { throw Self.posixError() }
        self.url = url
        self.directory = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    }

    func openRegular(_ name: String) throws -> (handle: FileHandle, byteCount: Int) {
        try DualTrackRecorder.validateRelativeFilename(name)
        let fd = openat(directory.fileDescriptor, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw Self.posixError() }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var info = stat()
        guard fstat(fd, &info) == 0 else { throw Self.posixError() }
        guard (info.st_mode & S_IFMT) == S_IFREG, let size = Int(exactly: info.st_size), size >= 0 else {
            throw RecordingStorageError.invalidFilename
        }
        return (handle, size)
    }

    func writeNew(_ data: Data, named name: String) throws {
        try DualTrackRecorder.validateRelativeFilename(name)
        let fd = openat(directory.fileDescriptor, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard fd >= 0 else { throw Self.posixError() }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do {
            try handle.write(contentsOf: data)
            try handle.close()
        } catch {
            try? unlinkFile(name)
            throw error
        }
    }

    func regularFileStat(_ name: String) throws -> stat? {
        try DualTrackRecorder.validateRelativeFilename(name)
        var info = stat()
        guard fstatat(directory.fileDescriptor, name, &info, AT_SYMLINK_NOFOLLOW) == 0 else {
            if errno == ENOENT { return nil }
            throw Self.posixError()
        }
        return (info.st_mode & S_IFMT) == S_IFREG ? info : nil
    }

    func unlinkFile(_ name: String) throws {
        try DualTrackRecorder.validateRelativeFilename(name)
        guard unlinkat(directory.fileDescriptor, name, 0) == 0 || errno == ENOENT else { throw Self.posixError() }
    }

    static func posixError() -> POSIXError { POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
}
