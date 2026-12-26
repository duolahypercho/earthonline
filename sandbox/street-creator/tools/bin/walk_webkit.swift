import Foundation
import AppKit
import WebKit

// Run only the offline gallery in a non-activating window. All QA scripts
// execute in its page world so media timing and SVG layout use real WebKit.
@main
@MainActor
struct GalleryQA {
    static func main() {
        let app = NSApplication.shared
        app.setActivationPolicy(.prohibited)
        let args = CommandLine.arguments
        guard args.count == 7, let width = Int(args[3]), let height = Int(args[4]) else {
            print("usage: walk_webkit <file> <test.js> <width> <height> <out_base> <mode>")
            exit(2)
        }
        let file = URL(fileURLWithPath: args[1]).standardizedFileURL
        let cfg = WKWebViewConfiguration()
        cfg.mediaTypesRequiringUserActionForPlayback = []
        cfg.websiteDataStore = .nonPersistent()
        let trace = """
        window.testErrors = [];
        window.addEventListener("error",e=>{if(e.message)window.testErrors.push(e.message+":"+e.lineno);});
        window.addEventListener("unhandledrejection", e=>window.testErrors.push(String(e.reason)));
        """
        cfg.userContentController.addUserScript(WKUserScript(source: trace, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        let box = NSRect(x: -9000, y: -9000, width: width, height: height)
        let window = NSWindow(contentRect: box, styleMask: [.borderless], backing: .buffered, defer: false)
        window.ignoresMouseEvents = true
        window.isOpaque = false
        window.alphaValue = 0
        let web = WKWebView(frame: NSRect(origin: .zero, size: box.size), configuration: cfg)
        if #available(macOS 14.0, *) { web.configuration.preferences.isTextInteractionEnabled = true }
        window.contentView = web
        window.orderBack(nil)
        let out = args[5]
        let script = try! String(contentsOfFile: args[2], encoding:.utf8)
        let mode = args[6]
        let timeout = DispatchWorkItem(block: { print("WebKit check timed out");exit(5) })
        DispatchQueue.main.asyncAfter(deadline:.now()+160, execute:timeout)
        web.loadFileURL(file, allowingReadAccessTo:file.deletingLastPathComponent())
        Task { @MainActor in
            do {
                for _ in 0..<700 {
                    if !web.isLoading && web.url != nil { break }
                    try await Task.sleep(nanoseconds:50_000_000)
                }
                if web.url == nil || web.isLoading {print("Gallery never opened");exit(3)}
                let result = try await web.callAsyncJavaScript(script, arguments:["mode": mode], in:nil, contentWorld:.page)
                guard let data = result as? String else {print("No response");exit(4)}
                try data.write(toFile: out+".json",atomically:true,encoding:.utf8)
                print(data.prefix(1150))
                try await Task.sleep(nanoseconds:300_000_000)
                let image = try await web.takeSnapshot(configuration:nil)
                guard let buffer = image.tiffRepresentation,
                      let png = NSBitmapImageRep(data:buffer)?.representation(using:.png,properties:[:]) else {
                    print("Snapshot unavailable");exit(6)
                }
                try png.write(to:URL(fileURLWithPath:out+".png"))
                window.orderOut(nil)
                if let object = try JSONSerialization.jsonObject(with: Data(data.utf8)) as? [String:Any], object["pass"] as? Bool == true {exit(0)}
                exit(1)
            } catch {
                print("WebKit failed", (error as NSError).userInfo)
                exit(7)
            }
        }
        app.run()
    }
}
