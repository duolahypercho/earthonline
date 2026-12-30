//! Stable Rust does not yet expose Windows AF_UNIX. Keep the existing
//! one-request stream protocol, local filesystem permissions and game lock.
//! No TCP port, daemon, or second event loop.
use std::fs;
use std::io;
use std::os::windows::{
    fs::OpenOptionsExt,
    io::{AsRawHandle, AsRawSocket, FromRawSocket, OwnedSocket, RawHandle, RawSocket},
    process::CommandExt,
};
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

// Only use the standard stream's read/write/timeouts (all SOL_SOCKET).
// Address operations go through Winsock with sockaddr_un, never sockaddr_in.
pub(super) type Stream = std::net::TcpStream;
pub(super) struct Listener(OwnedSocket);

const AF_UNIX: u16 = 1;
const SOCK_STREAM: i32 = 1;
const WSA_FLAG_OVERLAPPED: u32 = 1;
const WSA_FLAG_NO_HANDLE_INHERIT: u32 = 0x80;
const INVALID_SOCKET: RawSocket = RawSocket::MAX;

#[repr(C)]
struct Address {
    family: u16,
    name: [u8; 108],
}

impl Address {
    fn new(path: &Path) -> io::Result<Self> {
        let mut addr = Self { family: AF_UNIX, name: [0; 108] };
        let bytes = path.to_str().ok_or(io::ErrorKind::InvalidInput)?.as_bytes();
        if bytes.is_empty() || bytes.len() >= addr.name.len() || bytes.contains(&0) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "use a shorter EO_LIVE_DIR (socket path under 108 UTF-8 bytes)"));
        }
        addr.name[..bytes.len()].copy_from_slice(bytes);
        Ok(addr)
    }
}

#[link(name = "ws2_32")]
unsafe extern "system" {
    fn WSAStartup(version: u16, data: *mut u64) -> i32;
    fn WSAGetLastError() -> i32;
    fn WSASocketW(family: i32, kind: i32, protocol: i32, info: *const u8,
                  group: u32, flags: u32) -> RawSocket;
    fn bind(socket: RawSocket, address: *const Address, size: i32) -> i32;
    fn listen(socket: RawSocket, backlog: i32) -> i32;
    fn accept(socket: RawSocket, address: *mut u8, len: *mut i32) -> RawSocket;
    #[link_name = "connect"]
    fn socket_connect(socket: RawSocket, address: *const Address, size: i32) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileInformationByHandleEx(handle: RawHandle, class: i32, info: *mut u32, size: u32) -> i32;
}

fn last_error() -> io::Error {
    // SAFETY: reads only this thread's previous Winsock error.
    io::Error::from_raw_os_error(unsafe { WSAGetLastError() })
}

fn owned(raw: RawSocket) -> io::Result<OwnedSocket> {
    if raw == INVALID_SOCKET {
        return Err(last_error());
    }
    // SAFETY: only called on fresh, successful WSASocketW/accept results.
    Ok(unsafe { OwnedSocket::from_raw_socket(raw) })
}

fn socket() -> io::Result<OwnedSocket> {
    // Winsock is process-wide. Keep it initialized for detached clients
    // which can finish writing a response after the listener closes.
    static START: OnceLock<i32> = OnceLock::new();
    let result = *START.get_or_init(|| {
        // SAFETY: aligned space for WSADATA (<= 408 bytes on Win32 and Win64).
        let mut data = [0u64; 64];
        unsafe { WSAStartup(0x0202, data.as_mut_ptr()) }
    });
    if result != 0 {
        return Err(io::Error::from_raw_os_error(result));
    }
    // SAFETY: no protocol override, storage or socket supplied by the caller.
    owned(unsafe {
        WSASocketW(i32::from(AF_UNIX), SOCK_STREAM, 0, std::ptr::null(), 0,
                   WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT)
    })
}

impl Listener {
    pub(super) fn bind(path: &Path) -> io::Result<Self> {
        let addr = Address::new(path)?;
        let listener = socket()?;
        let raw = listener.as_raw_socket();
        // SAFETY: the socket remains owned; addr is a terminated sockaddr_un.
        if unsafe { bind(raw, &addr, size_of::<Address>() as i32) } != 0
            || unsafe { listen(raw, super::CLIENTS as i32) } != 0
        {
            return Err(last_error());
        }
        Ok(Self(listener))
    }

    pub(super) fn incoming(&self) -> impl Iterator<Item = io::Result<Stream>> + '_ {
        std::iter::repeat_with(|| {
            // SAFETY: the listener is borrowed; no peer address is requested.
            let raw = unsafe { accept(self.0.as_raw_socket(), std::ptr::null_mut(), std::ptr::null_mut()) };
            owned(raw).map(Stream::from)
        })
    }
}

pub(in crate::play::live) fn connect(path: &Path) -> io::Result<Stream> {
    let addr = Address::new(path)?;
    let stream = socket()?;
    // SAFETY: the socket is owned and addr outlives this synchronous call.
    if unsafe { socket_connect(stream.as_raw_socket(), &addr, size_of::<Address>() as i32) } != 0 {
        return Err(last_error());
    }
    Ok(Stream::from(stream))
}

pub(super) fn private_directory(dir: &Path) -> io::Result<()> {
    let root = std::env::var_os("SystemRoot").ok_or(io::ErrorKind::NotFound)?;
    let cmd = Path::new(&root).join("System32/WindowsPowerShell/v1.0/powershell.exe");
    let output = Command::new(cmd)
        .args(["-NoProfile", "-NonInteractive", "-Command",
               include_str!("../../../../../tools/earth_perf/private_state.ps1")])
        .env("EO_LIVE_DIR", dir)
        .creation_flags(0x08000000) // CREATE_NO_WINDOW
        .output()?;
    if !output.status.success() {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, String::from_utf8_lossy(&output.stderr)));
    }
    Ok(())
}

pub(super) fn is_socket(path: &Path) -> io::Result<bool> {
    // Never delete an ordinary file, symlink or junction at a stale endpoint.
    const OPEN_REPARSE_POINT: u32 = 0x00200000;
    const FILE_ATTRIBUTE_TAG_INFO: i32 = 9;
    const IO_REPARSE_TAG_AF_UNIX: u32 = 0x80000023;
    let file = fs::File::options().access_mode(0).custom_flags(OPEN_REPARSE_POINT).open(path)?;
    let mut info = [0u32; 2];
    // SAFETY: FILE_ATTRIBUTE_TAG_INFO is two DWORDs. The handle stays open.
    if unsafe { GetFileInformationByHandleEx(file.as_raw_handle(), FILE_ATTRIBUTE_TAG_INFO,
                                             info.as_mut_ptr(), size_of_val(&info) as u32) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(info[1] == IO_REPARSE_TAG_AF_UNIX)
}
