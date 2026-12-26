// Unity C# P/Invoke wrapper for psyche-pop-engine (C99 ABI v1.0).
// Place psyche.dll / libpsyche.so / libpsyche.dylib under Assets/Plugins/.
// Author: Tanveer (GitHub: TanveerD1) | License: MIT

using System;
using System.Runtime.InteropServices;

namespace PsychePopEngine
{
    public enum PsycheStatus : int
    {
        Ok = 0,
        ErrNullArg = -1,
        ErrInvalidArg = -2,
        ErrIo = -3,
        ErrOutOfMemory = -4,
        ErrBadMagic = -5,
        ErrBadVersion = -6,
        ErrBadSize = -7,
        ErrBadCrc = -8,
        ErrBadDims = -9,
        ErrBadSection = -10,
        ErrNonFinite = -11,
        ErrInvalidParam = -12,
        ErrHawkesUnstable = -13,
        ErrCapacityExceeded = -14
    }

    public enum PsycheArchetype : int
    {
        Civilian = 0,
        Guard = 1,
        Merchant = 2,
        Outlaw = 3
    }

    public enum PsycheBehaviorState : int
    {
        RoutineIdle = 0,
        AlertSuspicious = 1,
        FleeDefensive = 2,
        HostileConfront = 3,
        SocialAltruistic = 4
    }

    public enum PsycheEventType : int
    {
        Theft = 0,
        Violence = 1,
        Gift = 2,
        Explosion = 3,
        Rumor = 4,
        Greeting = 5,
        WeaponDrawn = 6
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct PsychePadBuffers
    {
        public IntPtr Pleasure;
        public IntPtr Arousal;
        public IntPtr Dominance;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct PsychePositionBuffers
    {
        public IntPtr PosX;
        public IntPtr PosY;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct PsycheHawkesBuffers
    {
        public IntPtr Panic;
        public IntPtr Outrage;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct PsycheWorldStats
    {
        public uint NpcCount;
        public uint MaxNpcs;
        public uint FastTicks;
        public uint MediumTicks;
        public uint SlowTicks;
        public uint PendingEvents;
        [MarshalAs(UnmanagedType.ByValArray, SizeConst = 5)]
        public uint[] StateCounts;
        public float MeanPleasure;
        public float MeanArousal;
        public float MeanDominance;
        public float MeanHawkesPanic;
        public float MeanHawkesOutrage;
        public float LastStepMs;
        public UIntPtr AllocatedBytes;
    }

    internal static class NativeMethods
    {
#if UNITY_IOS && !UNITY_EDITOR
        private const string LibName = "__Internal";
#else
        private const string LibName = "psyche";
#endif
        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
        public static extern PsycheStatus psyche_pack_load_file(string path, out IntPtr outPack);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern void psyche_pack_destroy(IntPtr pack);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr psyche_world_create(uint maxNpcs, IntPtr pack, ulong seed);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern void psyche_world_destroy(IntPtr world);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern PsycheStatus psyche_world_spawn_population(
            IntPtr world, uint count, PsycheArchetype archetype, float areaWidth, float areaHeight);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern PsycheStatus psyche_world_inject_event(
            IntPtr world, PsycheEventType type, float x, float y, float radius, float intensity);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern PsycheStatus psyche_world_step(IntPtr world, float dtSeconds, float timeOfDayHours);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern uint psyche_world_get_count(IntPtr world);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern PsycheStatus psyche_world_get_pad_buffers(IntPtr world, out PsychePadBuffers buffers);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern PsycheStatus psyche_world_get_positions(IntPtr world, out PsychePositionBuffers buffers);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr psyche_world_get_states(IntPtr world);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr psyche_world_get_trust(IntPtr world);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern PsycheStatus psyche_world_get_hawkes_buffers(IntPtr world, out PsycheHawkesBuffers buffers);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern PsycheStatus psyche_world_get_stats(IntPtr world, out PsycheWorldStats stats);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern PsycheStatus psyche_world_set_thompson_sampling(IntPtr world, int enabled);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern PsycheStatus psyche_world_set_gossip_enabled(IntPtr world, int enabled);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern UIntPtr psyche_world_snapshot_size(IntPtr world);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern int psyche_world_save_buffer(IntPtr world, byte[] outBuf, UIntPtr bufSize);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
        public static extern int psyche_world_load_buffer(IntPtr world, byte[] inBuf, UIntPtr bufSize);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
        public static extern int psyche_world_save_file(IntPtr world, string path);

        [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
        public static extern int psyche_world_load_file(IntPtr world, string path);
    }

    public sealed class PsychePack : IDisposable
    {
        internal IntPtr Handle { get; private set; }

        public PsychePack(string path)
        {
            var status = NativeMethods.psyche_pack_load_file(path, out IntPtr handle);
            if (status != PsycheStatus.Ok)
                throw new InvalidOperationException($"Failed to load parameter pack: {status}");
            Handle = handle;
        }

        public void Dispose()
        {
            if (Handle != IntPtr.Zero)
            {
                NativeMethods.psyche_pack_destroy(Handle);
                Handle = IntPtr.Zero;
            }
            GC.SuppressFinalize(this);
        }

        ~PsychePack() => Dispose();
    }

    public sealed class PsycheWorld : IDisposable
    {
        private readonly PsychePack _pack;
        private IntPtr _handle;

        public PsycheWorld(uint maxNpcs, PsychePack pack, ulong seed = 42UL)
        {
            _pack = pack ?? throw new ArgumentNullException(nameof(pack));
            _handle = NativeMethods.psyche_world_create(maxNpcs, pack.Handle, seed);
            if (_handle == IntPtr.Zero)
                throw new OutOfMemoryException($"psyche_world_create failed for maxNpcs={maxNpcs}");
        }

        public uint Count => NativeMethods.psyche_world_get_count(_handle);

        public void SpawnPopulation(uint count, PsycheArchetype archetype, float width = 100f, float height = 100f)
        {
            ThrowIfError(NativeMethods.psyche_world_spawn_population(_handle, count, archetype, width, height));
        }

        public void InjectEvent(PsycheEventType type, float x, float y, float radius = 0f, float intensity = 1f)
        {
            ThrowIfError(NativeMethods.psyche_world_inject_event(_handle, type, x, y, radius, intensity));
        }

        public void Step(float dtSeconds, float timeOfDayHours = 12f)
        {
            ThrowIfError(NativeMethods.psyche_world_step(_handle, dtSeconds, timeOfDayHours));
        }

        public void CopyStates(byte[] destination)
        {
            int n = (int)Count;
            IntPtr ptr = NativeMethods.psyche_world_get_states(_handle);
            Marshal.Copy(ptr, destination, 0, n);
        }

        public void CopyPleasure(float[] destination)
        {
            ThrowIfError(NativeMethods.psyche_world_get_pad_buffers(_handle, out var pad));
            Marshal.Copy(pad.Pleasure, destination, 0, (int)Count);
        }

        public void SyncPositionsFromGame(float[] x, float[] y)
        {
            ThrowIfError(NativeMethods.psyche_world_get_positions(_handle, out var pos));
            int n = (int)Count;
            Marshal.Copy(x, 0, pos.PosX, n);
            Marshal.Copy(y, 0, pos.PosY, n);
        }

        public PsycheWorldStats GetStats()
        {
            ThrowIfError(NativeMethods.psyche_world_get_stats(_handle, out var stats));
            return stats;
        }

        public void SetThompsonSampling(bool enabled)
        {
            ThrowIfError(NativeMethods.psyche_world_set_thompson_sampling(_handle, enabled ? 1 : 0));
        }

        public void SetGossipEnabled(bool enabled)
        {
            ThrowIfError(NativeMethods.psyche_world_set_gossip_enabled(_handle, enabled ? 1 : 0));
        }

        public byte[] SaveState()
        {
            var size = (int)NativeMethods.psyche_world_snapshot_size(_handle).ToUInt64();
            var buf = new byte[size];
            ThrowIfError((PsycheStatus)NativeMethods.psyche_world_save_buffer(_handle, buf, (UIntPtr)size));
            return buf;
        }

        public void LoadState(byte[] snapshot)
        {
            if (snapshot == null) throw new ArgumentNullException(nameof(snapshot));
            ThrowIfError((PsycheStatus)NativeMethods.psyche_world_load_buffer(_handle, snapshot, (UIntPtr)snapshot.Length));
        }

        public void SaveFile(string path)
        {
            ThrowIfError((PsycheStatus)NativeMethods.psyche_world_save_file(_handle, path));
        }

        public void LoadFile(string path)
        {
            ThrowIfError((PsycheStatus)NativeMethods.psyche_world_load_file(_handle, path));
        }

        private static void ThrowIfError(PsycheStatus status)
        {
            if (status != PsycheStatus.Ok)
                throw new InvalidOperationException($"Psyche engine error: {status}");
        }

        public void Dispose()
        {
            if (_handle != IntPtr.Zero)
            {
                NativeMethods.psyche_world_destroy(_handle);
                _handle = IntPtr.Zero;
            }
            GC.SuppressFinalize(this);
        }

        ~PsycheWorld() => Dispose();
    }
}
