// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Containers/Queue.h"
#include "HAL/Thread.h"
#include "HAL/Runnable.h"
#include "CaptureManager.generated.h"

class ASimCaptureSensorActor;
class ARGBASensorActor;
class ADepthSensorActor;
class AInstanceSensorActor;
class ALidarSensorActor;
class ARadarSensorActor;
class AGnssSensorActor;
class AImuSensorActor;
class AVertexSensorActor;		//Vertex修改
class FRunnableThread;
class FEvent;

// =============================================================================
// -- Per-frame capture payload ------------------------------------------------
// =============================================================================

/** One bone's transform: local-to-parent, ego-relative, and true world. */
struct FBoneCapture
{
	FString Name;              // UE bone name, e.g. "spine_01"
	int32 ParentIndex = -1;    // index into the Bones array; -1 = root
	FVector LocalPos;          // local position relative to parent (cm)
	FQuat LocalRot;            // local rotation relative to parent (quaternion)
	FVector WorldPos;          // position relative to ego actor origin (cm)
	FQuat WorldRot;            // rotation relative to ego actor origin
	FVector GlobalPos;         // TRUE world position (UE world space, cm)
	FQuat GlobalRot;           // TRUE world rotation (rotates with ego heading)
	bool bIsRoot = false;
};

/** Standard SMPL body parameters (24-joint, N-mocap ordering). */
struct FSMPLParams
{
	// transl: root translation in SMPL (Y-up) metres.
	TArray<float> Transl;          // 3
	// global_orient: root (pelvis) rotation as axis-angle (rotation vector).
	TArray<float> GlobalOrient;    // 3
	// body_pose: 24 joints' local rotations rel. to SMPL parent, axis-angle, incl. root.
	// Canonical SMPL packs 23 non-root joints here; we store 24 (root first, matching
	// global_orient) so downstream tools can slice directly.
	TArray<float> BodyPose;        // 24 * 3 = 72
	// shape params (no UE equivalent) — fixed zero.
	TArray<float> Betas;           // 10
	// Joint world positions (SMPL Y-up frame, metres), 24 in N-mocap order.
	TArray<FVector> JointsWorld;   // 24

	// ── Full SMPL-X params (smplx library convention), same frame as above. ──
	// body_pose_x: 21 body joints (excluding root/pelvis), axis-angle.
	TArray<float> BodyPoseX;       // 21 * 3 = 63
	// left/right hand: 15 joints each (i.m.r.p. + thumb, 3 phalanges), axis-angle.
	TArray<float> LeftHandPose;    // 15 * 3 = 45
	TArray<float> RightHandPose;   // 15 * 3 = 45
	// jaw + eye pose.
	TArray<float> JawPose;         // 3
	TArray<float> LEyePose;        // 3
	TArray<float> REyePose;        // 3
	// 55 SMPL-X joint world positions (SMPL Y-up metres), smplx joint order.
	TArray<FVector> JointsWorldX;  // 55
	// Each of the 55 joints' UE bone name (0..N order, for downstream referencing).
	TArray<FString> JointNameX;    // 55
};

/** One sensor/camera's intrinsics + extrinsics, for Python-side projection/viz. */
struct FCameraInfo
{
	FString Type;              // "rgb" | "depth" | "instance"
	FString Name;              // "fp" | "tp" ...
	float FOV = 90.0f;
	int32 Width = 0;
	int32 Height = 0;
	FTransform Offset;         // relative to ego (offset + rotation from config)
	FTransform World;          // sensor world pose (GetActorTransform)
	FString Bone;              // bone mounted on (empty = root-attached)
};

struct FActorVertexData			//Vertex修改
{
    FString ActorName;
    TArray<FVector> Vertices;		// world vertices
};

struct FFrameCaptureData
{
	uint64 FrameId = 0;
	double SimTime = 0.0;
	FIntPoint Size = FIntPoint(0, 0);

	/** Output-subtree label (e.g. "rgb_fp"); empty means not written. */
	FString SensorLabel;

	// RGB: BGRA8
	TArray<FColor> RGB;
	bool bHasRGB = false;

	// Depth: linearized meters, float32
	TArray<float> Depth;
	bool bHasDepth = false;

	// Instance mask: per-pixel stencil / instance ID (0..255)
	TArray<uint8> InstanceId;
	bool bHasInstance = false;

	// Instance segmentation colour mask (RGB per pixel = unique instance colour).
	TArray<FColor> InstanceRGB;
	bool bHasInstanceRGB = false;

	// LiDAR: flat x,y,z,intensity tuples (sensor-local metres).
	TArray<float> LidarPoints;
	bool bHasLidar = false;

	// Radar: flat velocity,azimuth,elevation,depth tuples.
	TArray<float> RadarDetections;
	bool bHasRadar = false;

	// GNSS: latitude, longitude, altitude (WGS84 degrees, degrees, metres).
	TArray<double> GnssFix;
	bool bHasGnss = false;

	// IMU: accelerometer xyz (m/s^2), gyroscope xyz (rad/s), compass (rad).
	TArray<float> ImuMeasurements;
	bool bHasImu = false;
	// Actor vertices: 
	TArray<FActorVertexData> ActorVertices;			//Vertex修改
	bool bHasVertices = false;

	// Ego actor pose (world) at capture time
	FVector EgoLocation = FVector::ZeroVector;
	FRotator EgoRotation = FRotator::ZeroRotator;
	bool bHasPose = false;

	FTransform SensorRelativeTransform = FTransform::Identity;

	// Skeletal pose: one entry per bone (all bones of the ego skeleton).
	TArray<FBoneCapture> Bones;
	bool bHasBones = false;

	// Skeleton-visualization source: tp camera RGB frame + its projection params.
	// Lets the writer draw the skeleton over the third-person view.
	TArray<FColor> VizRGB;              // BGRA8, tp camera view
	FTransform VizCamTransform;         // tp camera world pose (projection extrinsics)
	float VizFOV = 90.0f;
	int32 VizWidth = 0;
	int32 VizHeight = 0;
	bool bHasViz = false;               // all of the above valid

	// SMPL body parametrisation, computed from the UE skeleton each tick.
	FSMPLParams SMPL;
	bool bHasSMPL = false;

	// All sensors' intrinsics+extrinsics for Python-side projection/visualization.
	TArray<FCameraInfo> Sensors;
	bool bHasSensors = false;
};

// =============================================================================
// -- Asynchronous disk writer -------------------------------------------------
// =============================================================================

class FFrameWriter : public FRunnable
{
public:
	FFrameWriter(const FString& InOutputDir);
	virtual ~FFrameWriter();

	virtual bool Init() override { return true; }
	virtual uint32 Run() override;
	virtual void Stop() override;

	void Enqueue(FFrameCaptureData&& Data);
	void SetOutputDirectory(const FString& InOutputDir);
	void FlushAndWait();
	int64 GetFramesWritten() const { return FramesWritten.Load(EMemoryOrder::Relaxed); }

private:
	static void WriteFrameToDisk(const FFrameCaptureData& Data, const FString& OutputDir);

	FRunnableThread* Thread = nullptr;
	TAtomic<bool> bStop{false};
	TAtomic<int64> FramesWritten{0};
	TAtomic<int64> ActiveWrites{0};
	FString OutputDirectory;

	FCriticalSection QueueCS;
	TQueue<FFrameCaptureData, EQueueMode::Spsc> PendingFrames;
	FEvent* WakeEvent = nullptr;
};

// =============================================================================
// -- Sensor configuration (from simcapture_sensors.json) ------------------------
// =============================================================================

/** One entry of the sensor config file: type, name/label, pose, fov, size. */
struct FSensorSpec
{
	FString Type;      // "rgb" | "depth" | "instance"
	FString Name;      // view label, e.g. "fp" / "tp"
	FVector Offset = FVector::ZeroVector;   // cm, relative to mount (bone or root)
	FRotator Rotation = FRotator::ZeroRotator; // pitch/yaw/roll deg
	/** Bone to mount on. Empty = attach to the character root (offset relative
	 *  to the character, fixed as it moves). Non-empty = follow that bone's
	 *  orientation each frame; offset is relative to the bone's frame. */
	FString Bone;
	float FOV = 90.0f;
	int32 Width = 640;
	int32 Height = 480;

	// Bone-mounted sensors are driven manually by CaptureManager each tick;
	// root-mounted ones are engine-attached. Don't discard them differently.
	FString Label() const { return Type + TEXT("_") + Name; }
};

// =============================================================================
// -- Capture Manager ----------------------------------------------------------
// =============================================================================

/**
 * Manages a set of sensor AActors attached to an ego. Each game tick:
 *   - syncs each sensor actor's world transform to the ego (+ offset)
 *   - asks each sensor to CaptureFrame (RGB / Depth)
 *   - enqueues the assembled frame to the async disk writer
 *
 * Game-tick-driven, CARLA synchronous model: one captured frame per tick,
 * independent of machine performance.
 */
UCLASS(ClassGroup = (Sim), meta = (BlueprintSpawnableComponent))
class SIMCAPTURE_API UCaptureManager : public UActorComponent
{
	GENERATED_BODY()

public:
	UCaptureManager();

	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

	// -- Control API ----------------------------------------------------

	UFUNCTION(BlueprintCallable, Category = "SimCapture")
	bool StartCapture(const FString& OutputDir, int32 MaxFrames = 0);

	UFUNCTION(BlueprintCallable, Category = "SimCapture")
	void StopCapture();

	UFUNCTION(BlueprintCallable, Category = "SimCapture")
	int32 GetCapturedFrameCount() const { return CapturedFrames; }

	// -- Config ---------------------------------------------------------

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SimCapture|Sensor")
	int32 CaptureWidth = 640;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SimCapture|Sensor")
	int32 CaptureHeight = 480;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SimCapture|Sensor")
	float FOV = 90.0f;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SimCapture|Sensor")
	bool bCapturePose = true;

	/** Relative path (from project dir) to the sensor config JSON. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SimCapture|Sensor")
	FString SensorConfigPath = TEXT("simcapture_sensors.json");

private:
	void SpawnSensors();
	void DestroySensors();
	/** Create (deferred-spawn) the right sensor actor subclass for a spec. */
	ASimCaptureSensorActor* SpawnSensor(UWorld* World, const FSensorSpec& Spec);
	/** Sync a bone-mounted sensor to its bone's world transform each tick. */
	void UpdateBoneMountedSensors();
	/** Throttled dump of rgb_fp/rgb_tp views to Saved/LiveView/<frame>.png (~10fps). */
	void LiveViewDump();

	/** A spawned sensor plus its mounting info (bone name, if any). */
	struct FMountedSensor
	{
		ASimCaptureSensorActor* Sensor = nullptr;
		FString Bone;              // empty = root-attached (engine-driven)
		int32 BoneIndex = INDEX_NONE;
	};

	bool bIsCapturing = false;
	int32 CapturedFrames = 0;
	int32 TargetFrames = 0;
	FString OutputDirCache;

	/** Emit pose/viz/<frame>.png (skeleton over tp view) each captured frame.
	 *  Default ON; disable via a `{"type":"bone_viz","name":"off"}` sensor spec. */
	bool bBoneViz = true;

	/** Continuously dump rgb_fp/rgb_tp live views to Saved/LiveView/<frame>.png (~10fps) so the
	 *  control window can read them from disk (avoids capture_lit desyncing the TCP link).
	 *  Default ON; disable via a `{"type":"live_view","name":"off"}` sensor spec. */
	bool bLiveView = true;

	TArray<FMountedSensor> Sensors;

	FFrameWriter* Writer = nullptr;
};
