using System.Diagnostics;
using System.Runtime.InteropServices;

// Wire format per packet: frames per channel, WASAPI flags, QPC in 100 ns, interleaved s16 PCM.
internal static class Program
{
    [MTAThread]
    static int Main(string[] args)
    {
        try
        {
            if (args.Length is < 1 or > 2 || !int.TryParse(args[0], out var pid) || pid <= 0 || pid == Environment.ProcessId)
                throw new ArgumentException("Expected the rendering process ID and an optional channel count.");
            ushort channels = 1;
            if (args.Length == 2 && (!ushort.TryParse(args[1], out channels) || channels is < 1 or > 2))
                throw new ArgumentException("Channel count must be 1 or 2.");
            using var target = Process.GetProcessById(pid);
            var activate = new Activation { Type = 1, ProcessId = (uint)pid, Mode = 0 };
            var buffer = Marshal.AllocHGlobal(Marshal.SizeOf<Activation>());
            try
            {
                Marshal.StructureToPtr(activate, buffer, false);
                var prop = new BlobVariant { Type = 65, Size = Marshal.SizeOf<Activation>(), Data = buffer };
                var clientId = typeof(IAudioClient).GUID;
                var handler = new Completion();
                int hr = ActivateAudioInterfaceAsync(@"VAD\Process_Loopback", ref clientId, ref prop, handler, out var op);
                Marshal.ThrowExceptionForHR(hr);
                if (!handler.Ready.WaitOne(TimeSpan.FromSeconds(10))) throw new TimeoutException("WASAPI activation timeout");
                Marshal.ThrowExceptionForHR(handler.Result);
                Capture(target, handler.Client!, channels);
                GC.KeepAlive(op);
            }
            finally { Marshal.FreeHGlobal(buffer); }
            return 0;
        }
        catch (Exception error) { Console.Error.WriteLine(error.Message); return 1; }
    }

    static void Capture(Process target, IAudioClient client, ushort channels)
    {
        var format = new WaveFormat { Tag = 1, Channels = channels, Rate = 16000,
            BytesPerSecond = 32000u * channels, Align = (ushort)(2 * channels), Bits = 16 };
        client.Initialize(0, 0x80000000u | 0x20000u | 0x40000u, 0, 0, ref format, IntPtr.Zero);
        var captureId = typeof(IAudioCaptureClient).GUID;
        client.GetService(ref captureId, out object service);
        var capture = (IAudioCaptureClient)service;
        using var signal = new EventWaitHandle(false, EventResetMode.AutoReset);
        client.SetEventHandle(signal.SafeWaitHandle.DangerousGetHandle());
        using var writer = new BinaryWriter(Console.OpenStandardOutput());
        byte[] bytes = Array.Empty<byte>();
        client.Start();
        Console.Error.WriteLine("ready");
        try
        {
            while (!target.HasExited)
            {
                if (!signal.WaitOne(200)) continue;
                capture.GetNextPacketSize(out uint available);
                while (available > 0)
                {
                    capture.GetBuffer(out var ptr, out var frames, out var flags, out _, out var qpc);
                    var count = checked((int)frames * format.Align);
                    try
                    {
                        if (bytes.Length < count) Array.Resize(ref bytes, count);
                        if ((flags & 2) != 0) Array.Clear(bytes, 0, count);
                        else Marshal.Copy(ptr, bytes, 0, count);
                    }
                    finally { capture.ReleaseBuffer(frames); }
                    writer.Write(frames);
                    writer.Write(flags);
                    writer.Write(qpc);
                    writer.Write(bytes, 0, count);
                    writer.Flush();
                    capture.GetNextPacketSize(out available);
                }
            }
        }
        finally { client.Stop(); }
    }

    [DllImport("Mmdevapi.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    static extern int ActivateAudioInterfaceAsync(string device, ref Guid iid, ref BlobVariant data,
        ICompletion handler, out IOperation operation);
}
[StructLayout(LayoutKind.Sequential)]
struct Activation { public uint Type, ProcessId, Mode; }
[StructLayout(LayoutKind.Explicit, Size = 24)]
struct BlobVariant
{
    [FieldOffset(0)] public ushort Type;
    [FieldOffset(8)] public int Size;
    [FieldOffset(16)] public IntPtr Data;
}
[StructLayout(LayoutKind.Sequential, Pack = 2)]
struct WaveFormat { public ushort Tag, Channels; public uint Rate, BytesPerSecond; public ushort Align, Bits, Extra; }

[ComVisible(true), Guid("41D949AB-9862-444A-80F6-C261334DA5EB"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface ICompletion { [PreserveSig] int ActivateCompleted(IOperation op); }
[ComImport, Guid("72A22D78-CDE4-431D-B8CC-843A71199B6D"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IOperation { void GetActivateResult(out int result, [MarshalAs(UnmanagedType.IUnknown)] out object client); }
[ComVisible(true), ClassInterface(ClassInterfaceType.None)]
class Completion : ICompletion
{
    public readonly AutoResetEvent Ready = new(false);
    public IAudioClient? Client;
    public int Result;
    public int ActivateCompleted(IOperation op)
    {
        try { op.GetActivateResult(out Result, out object obj); if (Result >= 0) Client = (IAudioClient)obj; }
        catch (Exception ex) { Result = ex.HResult; }
        finally { Ready.Set(); }
        return 0;
    }
}
[ComImport, Guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioClient
{
    void Initialize(int mode, uint flags, long duration, long period, ref WaveFormat format, IntPtr session);
    void GetBufferSize(out uint frames);
    void GetStreamLatency(out long latency);
    void GetCurrentPadding(out uint frames);
    void IsFormatSupported(int mode, IntPtr format, IntPtr closest);
    void GetMixFormat(out IntPtr format);
    void GetDevicePeriod(out long defaultPeriod, out long minimumPeriod);
    void Start();
    void Stop();
    void Reset();
    void SetEventHandle(IntPtr handle);
    void GetService(ref Guid iid, [MarshalAs(UnmanagedType.IUnknown)] out object service);
}
[ComImport, Guid("C8ADBD64-E71E-48a0-A4DE-185C395CD317"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioCaptureClient
{
    void GetBuffer(out IntPtr data, out uint frames, out uint flags, out ulong devicePos, out ulong qpc);
    void ReleaseBuffer(uint frames);
    void GetNextPacketSize(out uint frames);
}
