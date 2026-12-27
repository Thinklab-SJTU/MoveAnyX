// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "CaptureManager.h"

#include <initializer_list>

#include "RGBASensorActor.h"
#include "DepthSensorActor.h"
#include "InstanceSensorActor.h"
#include "LidarSensorActor.h"
#include "RadarSensorActor.h"
#include "GnssSensorActor.h"
#include "ImuSensorActor.h"
#include "VertexSensorActor.h"		

#include "Engine/World.h"
#include "EngineUtils.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/Event.h"
#include "HAL/RunnableThread.h"
#include "HAL/PlatformProcess.h"
#include "HAL/PlatformFileManager.h"
#include "GenericPlatform/GenericPlatformFile.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Json.h"
#include "Dom/JsonValue.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "Serialization/JsonReader.h"
#include "Components/SkeletalMeshComponent.h"
#include "GameFramework/Character.h"
#include "Animation/AnimInstance.h"
#include "Animation/Skeleton.h"
#include "UObject/UnrealType.h"
#include "Containers/StringConv.h"		

// =============================================================================
// -- FFrameWriter -------------------------------------------------------------
// =============================================================================

FFrameWriter::FFrameWriter(const FString& InOutputDir)
	: OutputDirectory(InOutputDir)
{
	WakeEvent = FPlatformProcess::GetSynchEventFromPool(false);
	Thread = FRunnableThread::Create(this, TEXT("SimCaptureWriter"), 0, TPri_BelowNormal);
}

FFrameWriter::~FFrameWriter()
{
	Stop();
	delete Thread;
	Thread = nullptr;
	if (WakeEvent)
	{
		FPlatformProcess::ReturnSynchEventToPool(WakeEvent);
		WakeEvent = nullptr;
	}
}

void FFrameWriter::Stop()
{
	bStop = true;
	if (WakeEvent) WakeEvent->Trigger();
	if (Thread)
	{
		Thread->WaitForCompletion();
	}
}

uint32 FFrameWriter::Run()
{
	while (!bStop)
	{
		// Drain all currently-pending frames in one pass (robust vs. relying on
		// event signalling, which can miss wakeups when frames enqueue faster
		// than the single auto-reset event can signal).
		bool bProcessedAny = false;
		TArray<FFrameCaptureData> LocalBatch;
		{
			FScopeLock Lock(&QueueCS);
			FFrameCaptureData Frame;
			while (!bStop && PendingFrames.Dequeue(Frame))
			{
				LocalBatch.Add(MoveTemp(Frame));
			}
		}
		if (LocalBatch.Num() > 0)
		{
			++ActiveWrites;
			for (FFrameCaptureData& Frame : LocalBatch)
			{
				WriteFrameToDisk(Frame, OutputDirectory);
			}
			FramesWritten += LocalBatch.Num();
			--ActiveWrites;
			bProcessedAny = true;
		}

		if (!bProcessedAny)
		{
			// Nothing to do — wait on the wake event (with a timeout so we
			// also catch enqueues that race the event signal).
			if (WakeEvent)
			{
				WakeEvent->Wait(10);
			}
			else
			{
				FPlatformProcess::Sleep(0.001f);
			}
		}
	}
	return 0;
}

void FFrameWriter::Enqueue(FFrameCaptureData&& Data)
{
	{
		FScopeLock Lock(&QueueCS);
		PendingFrames.Enqueue(MoveTemp(Data));
	}
	if (WakeEvent) WakeEvent->Trigger();
}

void FFrameWriter::SetOutputDirectory(const FString& InOutputDir)
{
	FScopeLock Lock(&QueueCS);
	OutputDirectory = InOutputDir;
}

void FFrameWriter::FlushAndWait()
{
	// Wait until the queue is empty AND the writer has finished any batch it has
	// already dequeued (ActiveWrites==0), so nothing is mid-write on return.
	for (int32 i = 0; i < 2000; ++i)
	{
		{
			FScopeLock Lock(&QueueCS);
			if (PendingFrames.IsEmpty())
			{
				if (ActiveWrites.Load(EMemoryOrder::Relaxed) == 0)
				{
					break;
				}
			}
		}
		FPlatformProcess::Sleep(0.01f);
	}
}

// =============================================================================
// -- turbo colormap (25x8 simplified) + depth viz ------------------------------
// =============================================================================

namespace SimCaptureDepthViz
{
	// Compact turbo-like colormap: 16 anchors across red->red rainbow.
	static TArray<FLinearColor> MakeTurboLUT()
	{
		TArray<FLinearColor> Lut;
		Lut.Reserve(256);
		// 16 anchor colours (approximation of Google turbo).
		static const float Anchors[16][3] = {
			{0.189f,0.071f,0.232f},{0.208f,0.384f,0.972f},{0.287f,0.639f,0.362f},
			{0.679f,0.848f,0.040f},{0.998f,0.900f,0.000f},{0.984f,0.702f,0.063f},
			{0.977f,0.462f,0.073f},{0.928f,0.224f,0.082f},{0.733f,0.098f,0.094f},
			{0.471f,0.078f,0.120f},{0.341f,0.123f,0.471f},{0.267f,0.297f,0.745f},
			{0.269f,0.490f,0.823f},{0.350f,0.670f,0.827f},{0.529f,0.882f,0.714f},
			{0.750f,0.965f,0.434f},
		};
		for (int32 i = 0; i < 256; ++i)
		{
			const float T = i / 255.0f * 15.0f;
			const int32 i0 = FMath::Clamp(FMath::FloorToInt(T), 0, 15);
			const int32 i1 = FMath::Clamp(i0 + 1, 0, 15);
			const float Frac = T - i0;
			Lut.Add(FLinearColor(
				FMath::Lerp(Anchors[i0][0], Anchors[i1][0], Frac),
				FMath::Lerp(Anchors[i0][1], Anchors[i1][1], Frac),
				FMath::Lerp(Anchors[i0][2], Anchors[i1][2], Frac)));
		}
		return Lut;
	}

	/** Build a pseudocolour RGBA8 image from float32 depth (metres).
	 *  Uses 4 wrapped turbo cycles for easy depth discrimination. */
	static void EncodeDepthViz(const TArray<float>& Depth, int32 W, int32 H, TArray<FColor>& OutViz)
	{
		static const TArray<FLinearColor> LUT = MakeTurboLUT();
		constexpr int32 Cycles = 4;

		const int32 Num = W * H;
		OutViz.SetNumUninitialized(Num);

		// percentile bounds over valid depth
		TArray<float> Valid;
		Valid.Reserve(Num);
		for (float V : Depth) if (V > 0.05f) Valid.Add(V);
		float VMin = 0.0f, VMax = 100.0f;
		if (Valid.Num() > 0)
		{
			Valid.Sort();
			VMin = Valid[FMath::Max(0, Valid.Num() * 2 / 100)];
			VMax = Valid[FMath::Min(Valid.Num() - 1, Valid.Num() * 98 / 100)];
		}
		float Range = FMath::Max(VMax - VMin, 0.1f);

		for (int32 i = 0; i < Num; ++i)
		{
			const float D = Depth[i];
			if (D <= 0.05f)
			{
				OutViz[i] = FColor(0, 0, 0, 255); // invalid/background black
				continue;
			}
			float T = FMath::Clamp((D - VMin) / Range, 0.0f, 0.999f);
			float Cyclic = FMath::Frac(T * Cycles);
			int32 Idx = FMath::Clamp(FMath::FloorToInt(Cyclic * 255.0f), 0, 255);
			const FLinearColor& C = LUT[Idx];
			OutViz[i] = FColor(
				FMath::Clamp(FMath::FloorToInt(C.R * 255.0f), 0, 255),
				FMath::Clamp(FMath::FloorToInt(C.G * 255.0f), 0, 255),
				FMath::Clamp(FMath::FloorToInt(C.B * 255.0f), 0, 255), 255);
		}
	}
}

// =============================================================================
// -- UE skeleton -> SMPL body parametrisation ----------------------------------
// =============================================================================

namespace SimCaptureSMPL
{
	// Z-up (UE) -> Y-up (SMPL) coordinate-basis quaternion (verified: maps UE+X to
	// SMPL+Z, UE+Y to SMPL+X, UE+Z to SMPL+Y; a 120-deg rotation about (1,1,1)).
	static const FQuat QUpFlip(0.5f, 0.5f, 0.5f, 0.5f);

	/** quaternion -> axis-angle rotation vector (radians) as a length-3 array.
	 *  Angle is wrapped to [-pi, pi] so a near-identity quat reports ~0, not 2pi. */
	static void QuatToRotationVector(const FQuat& Q, float Out[3])
	{
		FQuat N = Q.GetNormalized();
		float AngleRad;
		FVector Axis;
		N.ToAxisAndAngle(Axis, AngleRad);
		// ToAxisAndAngle returns angle in [0, pi] about a unit axis; the sign is
		// preserved by the (flipped) axis. Wrap to [-pi, pi] so 2pi -> 0.
		if (AngleRad > PI) AngleRad -= 2.0f * PI;
		if (AngleRad < -PI) AngleRad += 2.0f * PI;
		Out[0] = Axis.X * AngleRad;
		Out[1] = Axis.Y * AngleRad;
		Out[2] = Axis.Z * AngleRad;
	}

	// SMPL 24-joint N-mocap order -> UE Manny bone name.
	static const FString UE_Bone[24] = {
		TEXT("pelvis"),        // 0 pelvis
		TEXT("left_hip"),      // 1 left_hip
		TEXT("right_hip"),     // 2 right_hip
		TEXT("spine1"),        // 3 spine_1
		TEXT("left_knee"),     // 4 left_knee
		TEXT("right_knee"),    // 5 right_knee
		TEXT("spine2"),        // 6 spine_2
		TEXT("left_ankle"),    // 7 left_ankle
		TEXT("right_ankle"),   // 8 right_ankle
		TEXT("spine3"),        // 9 spine_3
		TEXT("left_foot"),     // 10 left_foot
		TEXT("right_foot"),    // 11 right_foot
		TEXT("neck"),          // 12 neck
		TEXT("left_collar"),   // 13 left_collar
		TEXT("right_collar"),  // 14 right_collar
		TEXT("head"),          // 15 head
		TEXT("left_shoulder"), // 16 left_shoulder
		TEXT("right_shoulder"),// 17 right_shoulder
		TEXT("left_elbow"),    // 18 left_elbow
		TEXT("right_elbow"),   // 19 right_elbow
		TEXT("left_wrist"),    // 20 left_wrist
		TEXT("right_wrist"),   // 21 right_wrist
		TEXT("left_wrist"),    // 22 left_hand (SMPL-X has no separate hand bone; wrist as proxy)
		TEXT("right_wrist")    // 23 right_hand
	};

	// SMPL parent index for each joint (N-mocap SMPL hierarchy); -1 = root.
	static const int32 Parent[24] = {
		-1,   // 0 pelvis
		0,    // 1 left_hip
		0,    // 2 right_hip
		0,    // 3 spine_1
		1,    // 4 left_knee
		2,    // 5 right_knee
		3,    // 6 spine_2
		4,    // 7 left_ankle
		5,    // 8 right_ankle
		6,    // 9 spine_3
		7,    // 10 left_foot
		8,    // 11 right_foot
		9,    // 12 neck
		9,    // 13 left_collar
		9,    // 14 right_collar
		12,   // 15 head
		13,   // 16 left_shoulder
		14,   // 17 right_shoulder
		16,   // 18 left_elbow
		17,   // 19 right_elbow
		18,   // 20 left_wrist
		19,   // 21 right_wrist
		20,   // 22 left_hand
		21    // 23 right_hand
	};

	static void Compute(const TArray<FBoneCapture>& UE_Bones, FSMPLParams& Out, const FVector& EgoWorldPosM)
	{
		Out.Transl.SetNumUninitialized(3);
		Out.GlobalOrient.SetNumUninitialized(3);
		Out.BodyPose.SetNumUninitialized(24 * 3);
		Out.Betas.SetNumZeroed(10);
		Out.JointsWorld.SetNumUninitialized(24);

		// Index the UE bones by name (once per frame).
		TMap<FString, const FBoneCapture*> ByName;
		for (const FBoneCapture& B : UE_Bones) ByName.Add(B.Name, &B);

		// World rotations in SMPL (Y-up) frame, per SMPL joint. Missing bone -> identity.
		FQuat WorldRot[24];
		bool bHasJoint[24];
		for (int32 j = 0; j < 24; ++j)
		{
			const FBoneCapture* const* Found = ByName.Find(UE_Bone[j]);
			bHasJoint[j] = (Found && *Found);
			if (bHasJoint[j])
			{
				// UE world rot (X,Y,Z,W from FQuat) -> SMPL (Y-up) world rot.
				FQuat UeQ = (*Found)->WorldRot;
				WorldRot[j] = QUpFlip * UeQ * QUpFlip.Inverse();
			}
			else
			{
				WorldRot[j] = FQuat::Identity;
			}
		}

		// Per-joint local rotation relative to its SMPL parent; then axis-angle.
		for (int32 j = 0; j < 24; ++j)
		{
			FQuat LocalQ;
			if (Parent[j] < 0)
			{
				LocalQ = WorldRot[j]; // root (pelvis) -> global_orient
			}
			else
			{
				// local = world_j * world_parent^{-1}
				LocalQ = WorldRot[j] * WorldRot[Parent[j]].Inverse();
			}
			QuatToRotationVector(LocalQ, &Out.BodyPose[j * 3]);
		}

		// global_orient = root (pelvis) rotation.
		QuatToRotationVector(WorldRot[0], &Out.GlobalOrient[0]);

		// transl: root (ego) translation, UE world (X,Y,Z) m -> SMPL (Y-up, m).
		// SMPL Y=UE Z, SMPL Z=UE X, SMPL X=UE Y (matching QUpFlip).
		Out.Transl[0] = EgoWorldPosM.Y;
		Out.Transl[1] = EgoWorldPosM.Z;
		Out.Transl[2] = EgoWorldPosM.X;

		// Joint positions: UE bone world pos (relative to ego origin, cm) -> SMPL (Y-up, metres).
		for (int32 j = 0; j < 24; ++j)
		{
			const FBoneCapture* const* Found = ByName.Find(UE_Bone[j]);
			FVector P(0, 0, 0);
			if (Found && *Found)
			{
				const FVector Wp = (*Found)->WorldPos; // relative to ego origin, cm
				P = FVector(Wp.Y, Wp.Z, Wp.X);          // Z-up -> Y-up, keep as cm
			}
			Out.JointsWorld[j] = P * 0.01f;             // -> metres
		}
	}

	// ── Full SMPL-X support (smplx library joint order, 55 joints) ─────────────
	// J0..J21 body (J0=root/pelvis; smplx body_pose excludes root -> joints 1..21),
	// J22..J36 left hand, J37..J51 right hand, J52 jaw, J53/54 eyes.
	struct SMPLXJoint { const TCHAR* Name; int32 Parent; };
	static const SMPLXJoint SMPLX[55] = {
		// body
		{TEXT("pelvis"),         -1}, // 0
		{TEXT("left_hip"),        0}, // 1
		{TEXT("right_hip"),       0}, // 2
		{TEXT("spine1"),          0}, // 3
		{TEXT("left_knee"),       1}, // 4
		{TEXT("right_knee"),      2}, // 5
		{TEXT("spine2"),          3}, // 6
		{TEXT("left_ankle"),      4}, // 7
		{TEXT("right_ankle"),     5}, // 8
		{TEXT("spine3"),          6}, // 9
		{TEXT("left_foot"),       7}, // 10
		{TEXT("right_foot"),      8}, // 11
		{TEXT("neck"),            9}, // 12
		{TEXT("left_collar"),     9}, // 13
		{TEXT("right_collar"),    9}, // 14
		{TEXT("head"),           12}, // 15
		{TEXT("left_shoulder"),  13}, // 16
		{TEXT("right_shoulder"), 14}, // 17
		{TEXT("left_elbow"),     16}, // 18
		{TEXT("right_elbow"),    17}, // 19
		{TEXT("left_wrist"),     18}, // 20
		{TEXT("right_wrist"),    19}, // 21
		// left hand
		{TEXT("left_index1"),    20}, {TEXT("left_index2"),   22}, {TEXT("left_index3"), 23},
		{TEXT("left_middle1"),   20}, {TEXT("left_middle2"),  25}, {TEXT("left_middle3"), 26},
		{TEXT("left_pinky1"),    20}, {TEXT("left_pinky2"),   28}, {TEXT("left_pinky3"),  29},
		{TEXT("left_ring1"),     20}, {TEXT("left_ring2"),    31}, {TEXT("left_ring3"),   32},
		{TEXT("left_thumb1"),    20}, {TEXT("left_thumb2"),   34}, {TEXT("left_thumb3"),  35},
		// right hand
		{TEXT("right_index1"),    21}, {TEXT("right_index2"), 37}, {TEXT("right_index3"), 38},
		{TEXT("right_middle1"),   21}, {TEXT("right_middle2"),40}, {TEXT("right_middle3"), 41},
		{TEXT("right_pinky1"),    21}, {TEXT("right_pinky2"), 43}, {TEXT("right_pinky3"), 44},
		{TEXT("right_ring1"),     21}, {TEXT("right_ring2"),  46}, {TEXT("right_ring3"), 47},
		{TEXT("right_thumb1"),    21}, {TEXT("right_thumb2"), 49}, {TEXT("right_thumb3"), 50},
		// face
		{TEXT("jaw"),            15}, // 52
		{TEXT("left_eye_smplhf"),15}, // 53
		{TEXT("right_eye_smplhf"),15}, // 54
	};

	/** Compute standard smplx params (55 joints) into Out. Reuses the SMPL-24
	 *  world-frame maths (QUpFlip etc.) but over the full hierarchy. */
	static void ComputeSMPLX(const TArray<FBoneCapture>& UE_Bones, FSMPLParams& Out, const FVector& EgoWorldPosM)
	{
		Out.BodyPoseX.SetNumUninitialized(21 * 3);
		Out.LeftHandPose.SetNumUninitialized(15 * 3);
		Out.RightHandPose.SetNumUninitialized(15 * 3);
		Out.JawPose.SetNumUninitialized(3);
		Out.LEyePose.SetNumUninitialized(3);
		Out.REyePose.SetNumUninitialized(3);
		Out.JointsWorldX.SetNumUninitialized(55);
		// JointNameX holds FString (not POD) — must value-construct, else writing to
		// the uninitialized slots is use-of-uninitialized-memory / access violation.
		Out.JointNameX.SetNum(55);

		TMap<FString, const FBoneCapture*> ByName;
		for (const FBoneCapture& B : UE_Bones) ByName.Add(B.Name, &B);

		FQuat WorldRot[55];
		FVector WorldPosM[55];
		for (int32 j = 0; j < 55; ++j)
		{
			Out.JointNameX[j] = SMPLX[j].Name;
			const FBoneCapture* const* Found = ByName.Find(SMPLX[j].Name);
			if (Found && *Found)
			{
				const FBoneCapture& B = **Found;
				WorldRot[j] = QUpFlip * B.WorldRot * QUpFlip.Inverse();
				// WorldPos (ego-relative, cm) Z-up -> Y-up metres (matches SMPL-24).
				const FVector Wp = B.WorldPos;
				WorldPosM[j] = FVector(Wp.Y, Wp.Z, Wp.X) * 0.01f;
			}
			else
			{
				WorldRot[j] = FQuat::Identity;
				WorldPosM[j] = FVector::ZeroVector;
			}
		}

		// body_pose: 21 joints (1..21) relative to SMPL parent.
		for (int32 j = 1; j <= 21; ++j)
		{
			const int32 P = SMPLX[j].Parent;
			const FQuat LocalQ = WorldRot[j] * WorldRot[P].Inverse();
			QuatToRotationVector(LocalQ, &Out.BodyPoseX[(j - 1) * 3]);
		}
		// hands: 15 each relative to arm bones via their SMPL parent.
		auto HandPose = [&](float* Dst, int32 First, int32 ParentIdx)
		{
			for (int32 k = 0; k < 15; ++k)
			{
				const int32 J = First + k;
				const int32 P = SMPLX[J].Parent;
				const FQuat LocalQ = WorldRot[J] * WorldRot[P].Inverse();
				QuatToRotationVector(LocalQ, Dst + k * 3);
			}
		};
		HandPose(Out.LeftHandPose.GetData(), 22, 20);
		HandPose(Out.RightHandPose.GetData(), 37, 21);
		// face: jaw + eyes.
		QuatToRotationVector(WorldRot[52] * WorldRot[SMPLX[52].Parent].Inverse(), Out.JawPose.GetData());
		QuatToRotationVector(WorldRot[53] * WorldRot[SMPLX[53].Parent].Inverse(), Out.LEyePose.GetData());
		QuatToRotationVector(WorldRot[54] * WorldRot[SMPLX[54].Parent].Inverse(), Out.REyePose.GetData());

		for (int32 j = 0; j < 55; ++j) Out.JointsWorldX[j] = WorldPosM[j];
	}

	/** Joint i unshifted world position in UE frame (ego-relative cm) for overlay viz. */
	static FVector GetJointPosUE(const TArray<FBoneCapture>& UE_Bones, int32 SMPLIdx)
	{
		const FString& BoneName = UE_Bone[SMPLIdx];
		for (const FBoneCapture& B : UE_Bones)
			if (B.Name == BoneName) return B.WorldPos;
		return FVector::ZeroVector;
	}

	/** SMPL parent structure exposed for overlay drawing. */
	static int32 GetParent(int32 SMPLIdx) { return (SMPLIdx >= 0 && SMPLIdx < 24) ? Parent[SMPLIdx] : -1; }
}

// =============================================================================
// -- Skeleton visualization over a camera frame --------------------------------
// =============================================================================

namespace SimCaptureSkelViz
{
	/** Project a world point into camera pixel coords. Returns false if behind camera. */
	static bool ProjectToPixel(const FTransform& CamTransform, float Fov,
		int32 W, int32 H, const FVector& WorldPos, int32& OutU, int32& OutV)
	{
		// World -> camera local (UE: camera forward = +X, right = +Y, up = +Z).
		const FVector P = CamTransform.InverseTransformPosition(WorldPos);
		constexpr float NearClip = 1.0f; // cm
		if (P.X <= NearClip) return false;

		const float HalfTanH = FMath::Tan(FMath::DegreesToRadians(Fov * 0.5f));
		// UE FOVAngle is the horizontal FOV; derive the vertical from the aspect
		// ratio, otherwise the vertical axis is compressed and the skeleton is
		// pulled upward into a smaller figure (matches the Python viz).
		const float HalfTanV = HalfTanH * (float)H / (float)W;
		const float NdcX = (P.Y / P.X) / HalfTanH;
		const float NdcY = (P.Z / P.X) / HalfTanV;
		if (NdcX < -1.2f || NdcX > 1.2f || NdcY < -1.2f || NdcY > 1.2f) return false;

		OutU = FMath::Clamp(FMath::FloorToInt((0.5f + 0.5f * NdcX) * (float)W), 0, W - 1);
		OutV = FMath::Clamp(FMath::FloorToInt((0.5f - 0.5f * NdcY) * (float)H), 0, H - 1);
		return true;
	}

	static void SetPixel(TArray<FColor>& Canvas, int32 W, int32 H, int32 X, int32 Y, const FColor& C)
	{
		if (X < 0 || X >= W || Y < 0 || Y >= H) return;
		Canvas[Y * W + X] = C;
	}

	/** Bresenham line from (x0,y0) to (x1,y1). */
	static void DrawLine(TArray<FColor>& Canvas, int32 W, int32 H, int32 X0, int32 Y0, int32 X1, int32 Y1, const FColor& C)
	{
		const int32 Dx = FMath::Abs(X1 - X0);
		const int32 Sx = X0 < X1 ? 1 : -1;
		const int32 Dy = -FMath::Abs(Y1 - Y0);
		const int32 Sy = Y0 < Y1 ? 1 : -1;
		int32 Err = Dx + Dy;
		int32 X = X0, Y = Y0;
		for (int32 Iter = 0; Iter < 4096; ++Iter)
		{
			SetPixel(Canvas, W, H, X, Y, C);
			if (X == X1 && Y == Y1) break;
			const int32 E2 = 2 * Err;
			if (E2 >= Dy) { Err += Dy; X += Sx; }
			if (E2 <= Dx) { Err += Dx; Y += Sy; }
		}
	}

	static void DrawDot(TArray<FColor>& Canvas, int32 W, int32 H, int32 X, int32 Y, int32 R, const FColor& C)
	{
		for (int32 Dy = -R; Dy <= R; ++Dy)
			for (int32 Dx = -R; Dx <= R; ++Dx)
				if (Dx * Dx + Dy * Dy <= R * R)
					SetPixel(Canvas, W, H, X + Dx, Y + Dy, C);
	}

	static void DrawSkeleton(TArray<FColor>& Canvas, int32 W, int32 H, float Fov,
		const FTransform& CamTransform, const FTransform& EgoToWorld, const TArray<FBoneCapture>& Bones)
	{
		if (W <= 0 || H <= 0) return;

		const FColor LineColor(0, 255, 0, 255);   // green
		const FColor JointColor(255, 0, 0, 255);  // red

		// Project every bone to screen space. Bones store ego-origin-relative WorldPos,
		// so promote to world space before projecting against the world-space camera.
		TArray<FIntPoint> Screen; Screen.SetNum(Bones.Num());
		TArray<bool> Visible; Visible.SetNum(Bones.Num());
		for (int32 i = 0; i < Bones.Num(); ++i)
		{
			const FVector WorldPos = EgoToWorld.TransformPosition(Bones[i].WorldPos);
			Visible[i] = ProjectToPixel(CamTransform, Fov, W, H, WorldPos, Screen[i].X, Screen[i].Y);
		}

		// Draw parent-child edges first, then joints on top.
		for (int32 i = 0; i < Bones.Num(); ++i)
		{
			if (Bones[i].ParentIndex < 0 || !Visible[i]) continue;
			const int32 P = Bones[i].ParentIndex;
			if (P < 0 || P >= Bones.Num() || !Visible[P]) continue;
			DrawLine(Canvas, W, H, Screen[i].X, Screen[i].Y, Screen[P].X, Screen[P].Y, LineColor);
		}
		for (int32 i = 0; i < Bones.Num(); ++i)
		{
			if (Visible[i]) DrawDot(Canvas, W, H, Screen[i].X, Screen[i].Y, 3, JointColor);
		}
	}

	/** Draw the SMPL hierarchy (24 joints) in yellow over the tp view, for comparison. */
	static void DrawSMPLSkeleton(TArray<FColor>& Canvas, int32 W, int32 H, float Fov,
		const FTransform& CamTransform, const FTransform& EgoToWorld, const TArray<FBoneCapture>& Bones)
	{
		if (W <= 0 || H <= 0) return;

		const FColor SmplColor(255, 220, 0, 255); // yellow

		FIntPoint Scr[24];
		bool Vis[24];
		for (int32 j = 0; j < 24; ++j)
		{
			const FVector WorldPos = EgoToWorld.TransformPosition(SimCaptureSMPL::GetJointPosUE(Bones, j));
			Vis[j] = ProjectToPixel(CamTransform, Fov, W, H, WorldPos, Scr[j].X, Scr[j].Y);
		}
		for (int32 j = 0; j < 24; ++j)
		{
			const int32 P = SimCaptureSMPL::GetParent(j);
			if (P < 0 || !Vis[j] || !Vis[P]) continue;
			DrawLine(Canvas, W, H, Scr[j].X, Scr[j].Y, Scr[P].X, Scr[P].Y, SmplColor);
		}
		for (int32 j = 0; j < 24; ++j)
		{
			if (Vis[j]) DrawDot(Canvas, W, H, Scr[j].X, Scr[j].Y, 4, SmplColor);
		}
	}
}

void FFrameWriter::WriteFrameToDisk(const FFrameCaptureData& Data, const FString& OutputDir)
{
	const FString FrameStr = FString::Printf(TEXT("%08llu"), Data.FrameId);

	// Global ego pose is written exactly once per tick (bHasPose only on one frame).
	if (Data.bHasPose)
	{
		const FString PoseDir = FPaths::Combine(OutputDir, TEXT("pose"));
		IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*PoseDir);
		const FString PosePath = FPaths::Combine(PoseDir, FrameStr + TEXT(".json"));

		const auto MakeArr = [](std::initializer_list<double> Vals) {
			TArray<TSharedPtr<FJsonValue>> Arr;
			for (double V : Vals) Arr.Add(MakeShareable(new FJsonValueNumber(V)));
			return Arr;
		};

		TSharedPtr<FJsonObject> Root = MakeShareable(new FJsonObject());
		Root->SetNumberField(TEXT("frame"), (double)Data.FrameId);
		Root->SetNumberField(TEXT("sim_time"), Data.SimTime);
		Root->SetArrayField(TEXT("size"), MakeArr({ (double)Data.Size.X, (double)Data.Size.Y }));
		Root->SetArrayField(TEXT("location"), MakeArr({ Data.EgoLocation.X, Data.EgoLocation.Y, Data.EgoLocation.Z }));
		Root->SetArrayField(TEXT("rotation"), MakeArr({ Data.EgoRotation.Pitch, Data.EgoRotation.Yaw, Data.EgoRotation.Roll }));

		if (Data.bHasBones)
		{
			TArray<TSharedPtr<FJsonValue>> BonesArr;
			for (const FBoneCapture& B : Data.Bones)
			{
				TSharedPtr<FJsonObject> BObj = MakeShareable(new FJsonObject());
				BObj->SetStringField(TEXT("name"), B.Name);
				BObj->SetNumberField(TEXT("parent"), B.ParentIndex);
				BObj->SetArrayField(TEXT("pos"), MakeArr({ B.LocalPos.X, B.LocalPos.Y, B.LocalPos.Z }));
				BObj->SetArrayField(TEXT("rotq"), MakeArr({ B.LocalRot.X, B.LocalRot.Y, B.LocalRot.Z, B.LocalRot.W }));
				BObj->SetArrayField(TEXT("wpos"), MakeArr({ B.WorldPos.X, B.WorldPos.Y, B.WorldPos.Z }));
				BObj->SetArrayField(TEXT("wrotq"), MakeArr({ B.WorldRot.X, B.WorldRot.Y, B.WorldRot.Z, B.WorldRot.W }));
				BObj->SetArrayField(TEXT("gpos"), MakeArr({ B.GlobalPos.X, B.GlobalPos.Y, B.GlobalPos.Z }));
				BObj->SetArrayField(TEXT("grotq"), MakeArr({ B.GlobalRot.X, B.GlobalRot.Y, B.GlobalRot.Z, B.GlobalRot.W }));
				BonesArr.Add(MakeShareable(new FJsonValueObject(BObj)));
			}
			Root->SetArrayField(TEXT("bones"), BonesArr);
		}

		if (Data.bHasSMPL)
		{
			TSharedPtr<FJsonObject> SmplObj = MakeShareable(new FJsonObject());
			SmplObj->SetArrayField(TEXT("transl"), MakeArr({ Data.SMPL.Transl[0], Data.SMPL.Transl[1], Data.SMPL.Transl[2] }));
			SmplObj->SetArrayField(TEXT("global_orient"), MakeArr({ Data.SMPL.GlobalOrient[0], Data.SMPL.GlobalOrient[1], Data.SMPL.GlobalOrient[2] }));

			TArray<TSharedPtr<FJsonValue>> BodyArr;
			for (float V : Data.SMPL.BodyPose) BodyArr.Add(MakeShareable(new FJsonValueNumber(V)));
			SmplObj->SetArrayField(TEXT("body_pose"), BodyArr);

			TArray<TSharedPtr<FJsonValue>> BetaArr;
			for (float V : Data.SMPL.Betas) BetaArr.Add(MakeShareable(new FJsonValueNumber(V)));
			SmplObj->SetArrayField(TEXT("betas"), BetaArr);

			TArray<TSharedPtr<FJsonValue>> JointsArr;
			for (const FVector& Jw : Data.SMPL.JointsWorld)
				JointsArr.Add(MakeShareable(new FJsonValueArray(MakeArr({ Jw.X, Jw.Y, Jw.Z }))));
			SmplObj->SetArrayField(TEXT("joints_world"), JointsArr);

			// Full SMPL-X params (smplx library convention).
			if (Data.SMPL.BodyPoseX.Num() == 21 * 3)
			{
				auto Floats = [&](const TArray<float>& V) {
					TArray<TSharedPtr<FJsonValue>> A;
					for (float F : V) A.Add(MakeShareable(new FJsonValueNumber(F)));
					return A;
				};
				TSharedPtr<FJsonObject> X = MakeShareable(new FJsonObject());
				X->SetArrayField(TEXT("body_pose"), Floats(Data.SMPL.BodyPoseX));
				X->SetArrayField(TEXT("left_hand_pose"), Floats(Data.SMPL.LeftHandPose));
				X->SetArrayField(TEXT("right_hand_pose"), Floats(Data.SMPL.RightHandPose));
				X->SetArrayField(TEXT("jaw_pose"), Floats(Data.SMPL.JawPose));
				X->SetArrayField(TEXT("leye_pose"), Floats(Data.SMPL.LEyePose));
				X->SetArrayField(TEXT("reye_pose"), Floats(Data.SMPL.REyePose));
				TArray<TSharedPtr<FJsonValue>> JxArr;
				for (int32 j = 0; j < Data.SMPL.JointsWorldX.Num(); ++j)
					JxArr.Add(MakeShareable(new FJsonValueArray(MakeArr({
						Data.SMPL.JointsWorldX[j].X, Data.SMPL.JointsWorldX[j].Y, Data.SMPL.JointsWorldX[j].Z }))));
				X->SetArrayField(TEXT("joints_world"), JxArr);
				TArray<TSharedPtr<FJsonValue>> NmArr;
				for (const FString& N : Data.SMPL.JointNameX) NmArr.Add(MakeShareable(new FJsonValueString(N)));
				X->SetArrayField(TEXT("joint_names"), NmArr);
				SmplObj->SetObjectField(TEXT("smplx"), X);
			}

			Root->SetObjectField(TEXT("smpl"), SmplObj);
		}

		if (Data.bHasSensors)
		{
			TArray<TSharedPtr<FJsonValue>> SensArr;
			for (const FCameraInfo& C : Data.Sensors)
			{
				TSharedPtr<FJsonObject> CObj = MakeShareable(new FJsonObject());
				CObj->SetStringField(TEXT("type"), C.Type);
				CObj->SetStringField(TEXT("name"), C.Name);
				CObj->SetNumberField(TEXT("fov"), C.FOV);
				CObj->SetArrayField(TEXT("size"), MakeArr({ (double)C.Width, (double)C.Height }));
				// Relative-to-ego offset + its rotation.
				CObj->SetArrayField(TEXT("offset"), MakeArr({ C.Offset.GetLocation().X, C.Offset.GetLocation().Y, C.Offset.GetLocation().Z }));
				CObj->SetArrayField(TEXT("offset_rot"), MakeArr({ C.Offset.GetRotation().Rotator().Pitch, C.Offset.GetRotation().Rotator().Yaw, C.Offset.GetRotation().Rotator().Roll }));
				// World-space pose (extrinsics).
				CObj->SetArrayField(TEXT("world"), MakeArr({ C.World.GetLocation().X, C.World.GetLocation().Y, C.World.GetLocation().Z }));
				CObj->SetArrayField(TEXT("world_rot"), MakeArr({ C.World.GetRotation().Rotator().Pitch, C.World.GetRotation().Rotator().Yaw, C.World.GetRotation().Rotator().Roll }));
				CObj->SetStringField(TEXT("bone"), C.Bone);
				SensArr.Add(MakeShareable(new FJsonValueObject(CObj)));
			}
			Root->SetArrayField(TEXT("sensors"), SensArr);
		}

		FString JsonOut;
		auto Writer = TJsonWriterFactory<>::Create(&JsonOut);
		FJsonSerializer::Serialize(Root.ToSharedRef(), Writer);
		Writer->Close();
		JsonOut += TEXT("\n");
		FFileHelper::SaveStringToFile(JsonOut, *PosePath);

		// Skeleton viz PNG: overlay skeleton over the tp view -> pose/viz/<frame>.png.
		if (Data.bHasViz && Data.VizRGB.Num() > 0 && Data.Bones.Num() > 0)
		{
			const FString VizDir = FPaths::Combine(PoseDir, TEXT("viz"));
			IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*VizDir);

			const int32 VW = Data.VizWidth > 0 ? Data.VizWidth : Data.Size.X;
			const int32 VH = Data.VizHeight > 0 ? Data.VizHeight : Data.Size.Y;
			if (Data.VizRGB.Num() >= VW * VH)
			{
				TArray<FColor> Viz;
				Viz.SetNumUninitialized(VW * VH);
				for (int32 p = 0; p < VW * VH; ++p) Viz[p] = Data.VizRGB[p];

				const FTransform& Ego = Data.SensorRelativeTransform;
				const FTransform& Cam = Data.VizCamTransform;
				SimCaptureSkelViz::DrawSkeleton(Viz, VW, VH, Data.VizFOV, Cam, Ego, Data.Bones);
				SimCaptureSkelViz::DrawSMPLSkeleton(Viz, VW, VH, Data.VizFOV, Cam, Ego, Data.Bones);

				const FString VizPath = FPaths::Combine(VizDir, FrameStr + TEXT(".png"));
				const FImageView View(Viz.GetData(), VW, VH);
				FImageUtils::SaveImageByExtension(*VizPath, View);
			}
		}
	}

	// Everything sensor-specific goes under <OutputDir>/<SensorLabel>/.
	if (Data.SensorLabel.IsEmpty())
	{
		return;
	}
	const FString SensorRoot = FPaths::Combine(OutputDir, Data.SensorLabel);

	if (Data.bHasRGB && Data.RGB.Num() > 0)
	{
		IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*SensorRoot);
		const FString FilePath = FPaths::Combine(SensorRoot, FrameStr + TEXT(".png"));
		const FImageView View(Data.RGB.GetData(), Data.Size.X, Data.Size.Y);
		FImageUtils::SaveImageByExtension(*FilePath, View);
	}

	if (Data.bHasDepth && Data.Depth.Num() > 0)
	{
		IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*SensorRoot);
		const FString FilePath = FPaths::Combine(SensorRoot, FrameStr + TEXT(".bin"));
		TArray<uint8> Bytes;
		Bytes.SetNumUninitialized(Data.Depth.Num() * sizeof(float));
		FMemory::Memcpy(Bytes.GetData(), Data.Depth.GetData(), Data.Depth.Num() * sizeof(float));
		FFileHelper::SaveArrayToFile(Bytes, *FilePath);

		// Pseudocolour PNG for visual debug (<SensorLabel>/viz/).
		const int32 W = Data.Size.X, H = Data.Size.Y;
		if (W > 0 && H > 0)
		{
			const FString VizDir = FPaths::Combine(SensorRoot, TEXT("viz"));
			IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*VizDir);
			TArray<FColor> Viz;
			SimCaptureDepthViz::EncodeDepthViz(Data.Depth, W, H, Viz);
			if (Viz.Num() == W * H)
			{
				const FImageView View(Viz.GetData(), W, H);
				const FString VizPath = FPaths::Combine(VizDir, FrameStr + TEXT(".png"));
				FImageUtils::SaveImageByExtension(*VizPath, View);
			}
		}
	}

	// Instance segmentation: save the colour-coded instance mask PNG.
	if (Data.bHasInstanceRGB && Data.InstanceRGB.Num() > 0)
	{
		const int32 W = Data.Size.X, H = Data.Size.Y;
		if (W > 0 && H > 0 && Data.InstanceRGB.Num() == W * H)
		{
			IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*SensorRoot);
			const FImageView View(Data.InstanceRGB.GetData(), W, H);
			const FString FilePath = FPaths::Combine(SensorRoot, FrameStr + TEXT(".png"));
			FImageUtils::SaveImageByExtension(*FilePath, View);
		}
	}

	if (Data.bHasGnss || Data.bHasImu)
	{
		IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*SensorRoot);
		TSharedPtr<FJsonObject> SensorJson = MakeShareable(new FJsonObject());
		SensorJson->SetNumberField(TEXT("frame"), (double)Data.FrameId);
		SensorJson->SetNumberField(TEXT("sim_time"), Data.SimTime);
		if (Data.bHasGnss && Data.GnssFix.Num() >= 3)
		{
			SensorJson->SetStringField(TEXT("type"), TEXT("gnss"));
			SensorJson->SetNumberField(TEXT("latitude_deg"), Data.GnssFix[0]);
			SensorJson->SetNumberField(TEXT("longitude_deg"), Data.GnssFix[1]);
			SensorJson->SetNumberField(TEXT("altitude_m"), Data.GnssFix[2]);
		}
		if (Data.bHasImu && Data.ImuMeasurements.Num() >= 7)
		{
			SensorJson->SetStringField(TEXT("type"), TEXT("imu"));
			TArray<TSharedPtr<FJsonValue>> Accel, Gyro;
			for (int32 Index = 0; Index < 3; ++Index)
			{
				Accel.Add(MakeShareable(new FJsonValueNumber(Data.ImuMeasurements[Index])));
				Gyro.Add(MakeShareable(new FJsonValueNumber(Data.ImuMeasurements[Index + 3])));
			}
			SensorJson->SetArrayField(TEXT("accelerometer_m_s2"), Accel);
			SensorJson->SetArrayField(TEXT("gyroscope_rad_s"), Gyro);
			SensorJson->SetNumberField(TEXT("compass_rad"), Data.ImuMeasurements[6]);
		}
		FString SensorJsonText;
		auto SensorWriter = TJsonWriterFactory<>::Create(&SensorJsonText);
		FJsonSerializer::Serialize(SensorJson.ToSharedRef(), SensorWriter);
		SensorWriter->Close();
		SensorJsonText += TEXT("\n");
		FFileHelper::SaveStringToFile(SensorJsonText,
			*FPaths::Combine(SensorRoot, FrameStr + TEXT(".json")));
	}

	if (Data.bHasVertices && Data.ActorVertices.Num() > 0)			
	{
		IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*SensorRoot);
		const FString FilePath = FPaths::Combine(SensorRoot, FrameStr + TEXT(".bin"));

		TArray<uint8> Bytes;
		const auto Append = [&Bytes](const void* Ptr, int32 Size)
		{
			Bytes.Append(static_cast<const uint8*>(Ptr), Size);
		};

		const uint32 ActorCount = static_cast<uint32>(Data.ActorVertices.Num());
		Append(&ActorCount, sizeof(ActorCount));

		for (const FActorVertexData& ActorData : Data.ActorVertices)
		{
			FTCHARToUTF8 NameUtf8(*ActorData.ActorName);
			const uint32 NameLength = NameUtf8.Length();
			const uint32 VertexCount = ActorData.Vertices.Num();

			Append(&NameLength, sizeof(NameLength));
			Append(NameUtf8.Get(), NameLength);
			Append(&VertexCount, sizeof(VertexCount));
			Append(ActorData.Vertices.GetData(), VertexCount * sizeof(FVector));
		}

		FFileHelper::SaveArrayToFile(Bytes, *FilePath);
	}
}

// =============================================================================
// -- UCaptureManager ----------------------------------------------------------
// =============================================================================

/** Capture the ego's skeletal pose (all bones, local-to-parent + world). */
static void CaptureSkeletalPose(AActor* Owner, FFrameCaptureData& Out)
{
	if (!Owner) return;

	USkeletalMeshComponent* SkelMesh = nullptr;
	if (ACharacter* Chr = Cast<ACharacter>(Owner))
	{
		SkelMesh = Chr->GetMesh();
	}
	if (!SkelMesh)
	{
		// Replay actors can own both the SMPL-X source and G1 target. Capture the
		// embodiment selected by SetReplayVisibility instead of blindly taking
		// the first skeletal component (which is always SMPL-X on that actor).
		TArray<USkeletalMeshComponent*> SkeletalMeshes;
		Owner->GetComponents<USkeletalMeshComponent>(SkeletalMeshes);
		for (USkeletalMeshComponent* Candidate : SkeletalMeshes)
		{
			if (IsValid(Candidate) && Candidate->GetSkeletalMeshAsset()
				&& Candidate->IsVisible() && !Candidate->bHiddenInGame)
			{
				SkelMesh = Candidate;
				break;
			}
		}
		if (!SkelMesh && SkeletalMeshes.Num() > 0)
		{
			SkelMesh = SkeletalMeshes[0];
		}
	}

	const USkeletalMesh* MeshAsset = SkelMesh ? SkelMesh->GetSkeletalMeshAsset() : nullptr;
	const USkeleton* Skeleton = MeshAsset ? MeshAsset->GetSkeleton() : nullptr;
	if (!Skeleton) return;

	const FReferenceSkeleton& RefSkel = Skeleton->GetReferenceSkeleton();
	const int32 NumBones = RefSkel.GetNum();

	// World space of the ego actor origin, so bone world positions are relative to it.
	const FTransform EgoToWorld = Owner->GetActorTransform();

	Out.Bones.Reset();
	Out.Bones.Reserve(NumBones);
	for (int32 i = 0; i < NumBones; ++i)
	{
		FBoneCapture B;
		B.Name = RefSkel.GetBoneName(i).ToString();
		B.ParentIndex = RefSkel.GetParentIndex(i);

		const FTransform BoneWorld = SkelMesh->GetBoneTransform(i);

		// True skeleton local: relative to the parent bone (world-space parent inverse).
		if (B.ParentIndex >= 0)
		{
			const FTransform ParentWorld = SkelMesh->GetBoneTransform(B.ParentIndex);
			const FTransform Local = BoneWorld.GetRelativeTransform(ParentWorld);
			B.LocalPos = Local.GetTranslation();
			B.LocalRot = Local.GetRotation();
		}
		else
		{
			B.bIsRoot = true;
			// Root's "local" is its world pos/rot (nothing higher to be relative to).
			B.LocalPos = BoneWorld.GetTranslation();
			B.LocalRot = BoneWorld.GetRotation();
		}

		// World position/rotation relative to the ego actor origin.
		const FTransform BoneEgo = BoneWorld.GetRelativeTransform(EgoToWorld);
		B.WorldPos = BoneEgo.GetTranslation();
		B.WorldRot = BoneEgo.GetRotation();
		// TRUE world space (rotates with ego heading; matches the rendered mesh).
		B.GlobalPos = BoneWorld.GetTranslation();
		B.GlobalRot = BoneWorld.GetRotation();
		Out.Bones.Add(MoveTemp(B));
	}
	Out.bHasBones = true;
}

static bool ReadAnimFloatLike(UAnimInstance* Anim, const TCHAR* VarName, float& OutValue)
{
	if (!IsValid(Anim))
	{
		return false;
	}

	FProperty* Property = FindFProperty<FProperty>(Anim->GetClass(), VarName);
	FNumericProperty* NumericProperty = CastField<FNumericProperty>(Property);
	if (NumericProperty == nullptr || !NumericProperty->IsFloatingPoint())
	{
		return false;
	}

	OutValue = static_cast<float>(
		NumericProperty->GetFloatingPointPropertyValue(
			NumericProperty->ContainerPtrToValuePtr<void>(Anim)));
	return true;
}

static bool ReadHeadControlAngles(USkeletalMeshComponent* SkelMesh, FRotator& OutHeadRot)
{
	if (!IsValid(SkelMesh))
	{
		return false;
	}

	UAnimInstance* Anim = SkelMesh->GetAnimInstance();
	float Pitch = 0.0f;
	float Yaw = 0.0f;
	float Roll = 0.0f;
	if (!ReadAnimFloatLike(Anim, TEXT("HeadPitch"), Pitch)) return false;
	if (!ReadAnimFloatLike(Anim, TEXT("HeadYaw"), Yaw)) return false;
	if (!ReadAnimFloatLike(Anim, TEXT("HeadRoll"), Roll)) return false;

	OutHeadRot = FRotator(Pitch, Yaw, Roll);
	return true;
}

UCaptureManager::UCaptureManager()
{
	PrimaryComponentTick.bCanEverTick = true;
	PrimaryComponentTick.bStartWithTickEnabled = true;
	PrimaryComponentTick.TickGroup = TG_PostPhysics;
}

void UCaptureManager::BeginPlay()
{
	Super::BeginPlay();
	SetComponentTickEnabled(true);
	PrimaryComponentTick.TickGroup = TG_PostPhysics;
	SpawnSensors();
}

void UCaptureManager::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	StopCapture();
	DestroySensors();
	if (Writer)
	{
		delete Writer;
		Writer = nullptr;
	}
	Super::EndPlay(EndPlayReason);
}

void UCaptureManager::SpawnSensors()
{
	UWorld* World = GetWorld();
	if (!World || !GetOwner()) return;

	// Load sensor specs from the config file (project dir).
	FString ConfigPath = FPaths::ProjectDir() / SensorConfigPath;
	FString JsonText;
	if (!FFileHelper::LoadFileToString(JsonText, *ConfigPath))
	{
		UE_LOG(LogTemp, Warning, TEXT("[SimCapture] cannot read sensor config '%s' — no sensors spawned"), *ConfigPath);
		return;
	}

	TArray<TSharedPtr<FJsonValue>> RootArr;
	{
		auto Reader = TJsonReaderFactory<>::Create(JsonText);
		if (!FJsonSerializer::Deserialize(Reader, RootArr))
		{
			UE_LOG(LogTemp, Warning, TEXT("[SimCapture] failed to parse sensor config '%s'"), *ConfigPath);
			return;
		}
	}

	TArray<FSensorSpec> Specs;
	for (const TSharedPtr<FJsonValue>& Val : RootArr)
	{
		const TSharedPtr<FJsonObject>* ObjPtr = nullptr;
		if (!Val->TryGetObject(ObjPtr) || !ObjPtr) continue;
		const TSharedPtr<FJsonObject>& Obj = *ObjPtr;

		FSensorSpec Spec;
		Spec.Type = Obj->GetStringField(TEXT("type")).ToLower();
		Spec.Name = Obj->GetStringField(TEXT("name"));
		Spec.Offset.X = Obj->GetNumberField(TEXT("offset_x"));
		Spec.Offset.Y = Obj->GetNumberField(TEXT("offset_y"));
		Spec.Offset.Z = Obj->GetNumberField(TEXT("offset_z"));
		Spec.Rotation.Pitch = Obj->GetNumberField(TEXT("pitch"));
		Spec.Rotation.Yaw = Obj->GetNumberField(TEXT("yaw"));
		Spec.Rotation.Roll = Obj->GetNumberField(TEXT("roll"));
		if (Obj->HasField(TEXT("bone")))
			Spec.Bone = Obj->GetStringField(TEXT("bone"));
		Spec.FOV = Obj->GetNumberField(TEXT("fov"));
		Spec.Width = Obj->GetIntegerField(TEXT("width"));
		Spec.Height = Obj->GetIntegerField(TEXT("height"));

		// Special "bone_viz" spec: not a spawned sensor — toggles pose/viz skeleton PNG.
		if (Spec.Type == TEXT("bone_viz"))
		{
			bBoneViz = (Spec.Name.Compare(TEXT("off"), ESearchCase::IgnoreCase) != 0);
			UE_LOG(LogTemp, Log, TEXT("[SimCapture] bone_viz config -> %s"), bBoneViz ? TEXT("on") : TEXT("off"));
			continue;
		}

		// Special "live_view" spec: toggles the continuous fp/tp Saved/LiveView dump.
		if (Spec.Type == TEXT("live_view"))
		{
			bLiveView = (Spec.Name.Compare(TEXT("off"), ESearchCase::IgnoreCase) != 0);
			UE_LOG(LogTemp, Log, TEXT("[SimCapture] live_view config -> %s"), bLiveView ? TEXT("on") : TEXT("off"));
			continue;
		}

		Specs.Add(Spec);
	}

	if (Specs.Num() == 0)
	{
		UE_LOG(LogTemp, Warning, TEXT("[SimCapture] sensor config '%s' has no entries"), *ConfigPath);
		return;
	}

	AInstanceSensorActor* AnnotationOwner = nullptr;

	// Spawn one sensor actor per spec.
	for (const FSensorSpec& Spec : Specs)
	{
		ASimCaptureSensorActor* Sensor = SpawnSensor(World, Spec);
		if (!Sensor) continue;

		Sensor->SensorLabel = Spec.Label();
		Sensor->CaptureWidth = Spec.Width;
		Sensor->CaptureHeight = Spec.Height;
		Sensor->FOV = Spec.FOV;
		Sensor->RelativeOffset = FTransform(Spec.Rotation, Spec.Offset);
		Sensor->FinishSpawning(GetOwner()->GetActorTransform());

		const bool bBoneMounted = !Spec.Bone.IsEmpty();

		// Root-mount: attach to the ego so the engine follows position + yaw.
		// Bone-mount: keep free — CaptureManager drives it from the bone each tick.
		if (!bBoneMounted)
		{
			USceneComponent* EgoRoot = GetOwner()->GetRootComponent();
			if (EgoRoot && Sensor->GetRootComponent())
			{
				Sensor->GetRootComponent()->AttachToComponent(EgoRoot, FAttachmentTransformRules::KeepRelativeTransform);
				Sensor->SetActorRelativeLocation(Spec.Offset);
				Sensor->SetActorRelativeRotation(Spec.Rotation);
			}
		}

		Sensor->InitializeSensor();
		if (!AnnotationOwner && Sensor->IsA<AInstanceSensorActor>())
		{
			AnnotationOwner = CastChecked<AInstanceSensorActor>(Sensor);
		}
		Sensors.Add({ Sensor, Spec.Bone, INDEX_NONE });

		UE_LOG(LogTemp, Log, TEXT("[SimCapture] spawned sensor %s (%s) off=(%.0f,%.0f,%.0f) fov=%.0f bone='%s'"),
			*Spec.Label(), *Spec.Type, Spec.Offset.X, Spec.Offset.Y, Spec.Offset.Z, Spec.FOV, *Spec.Bone);
	}

	// A single stable annotation pass is shared by all instance cameras. Repeating
	// it per sensor changes actor colours and lets render-state updates leak across
	// the first captured frames.
	if (AnnotationOwner)
	{
		AnnotationOwner->AnnotateWorld(World);
		TArray<UPrimitiveComponent*> AnnotationPrimitives;
		AnnotationOwner->GetAnnotationPrimitives(AnnotationPrimitives);
		for (const FMountedSensor& Mounted : Sensors)
		{
			if (auto* Instance = Cast<AInstanceSensorActor>(Mounted.Sensor))
			{
				Instance->SetAnnotationPrimitives(AnnotationPrimitives);
			}
			else if (Mounted.Sensor)
			{
				Mounted.Sensor->HidePrimitives(AnnotationPrimitives);
			}
		}

		FlushRenderingCommands();
	}
}

ASimCaptureSensorActor* UCaptureManager::SpawnSensor(UWorld* World, const FSensorSpec& Spec)
{
	if (!World) return nullptr;

	UClass* ActorClass = nullptr;
	if (Spec.Type == TEXT("rgb")) ActorClass = ARGBASensorActor::StaticClass();
	else if (Spec.Type == TEXT("depth")) ActorClass = ADepthSensorActor::StaticClass();
	else if (Spec.Type == TEXT("instance")) ActorClass = AInstanceSensorActor::StaticClass();
	else if (Spec.Type == TEXT("lidar")) ActorClass = ALidarSensorActor::StaticClass();
	else if (Spec.Type == TEXT("radar")) ActorClass = ARadarSensorActor::StaticClass();
	else if (Spec.Type == TEXT("gnss")) ActorClass = AGnssSensorActor::StaticClass();
	else if (Spec.Type == TEXT("imu")) ActorClass = AImuSensorActor::StaticClass();
	else if (Spec.Type == TEXT("vertex")) ActorClass = AVertexSensorActor::StaticClass();	
	else
	{
		UE_LOG(LogTemp, Warning, TEXT("[SimCapture] unknown sensor type '%s' — skipped"), *Spec.Type);
		return nullptr;
	}

	ASimCaptureSensorActor* Sensor = World->SpawnActorDeferred<ASimCaptureSensorActor>(ActorClass, GetOwner()->GetActorTransform());
	return Sensor;
}

void UCaptureManager::DestroySensors()
{
	for (const FMountedSensor& Mt : Sensors)
	{
		if (Mt.Sensor) Mt.Sensor->Destroy();
	}
	Sensors.Reset();  
}

void UCaptureManager::UpdateBoneMountedSensors()
{
	USkeletalMeshComponent* SkelMesh =
		Cast<ACharacter>(GetOwner()) ? Cast<ACharacter>(GetOwner())->GetMesh() : nullptr;
	if (!SkelMesh || !SkelMesh->GetSkeletalMeshAsset()) return;

	const USkeleton* Skeleton = SkelMesh->GetSkeletalMeshAsset()->GetSkeleton();
	if (!Skeleton) return;

	for (FMountedSensor& Mt : Sensors)
	{
		if (!Mt.Sensor || Mt.Bone.IsEmpty()) continue;

		// Cache the bone index on first lookup.
		if (Mt.BoneIndex < 0)
		{
			Mt.BoneIndex = Skeleton->GetReferenceSkeleton().FindBoneIndex(*Mt.Bone);
			if (Mt.BoneIndex < 0)
			{
				UE_LOG(LogTemp, Warning, TEXT("[SimCapture] sensor '%s' bone '%s' not found — treating as root."),
					*Mt.Sensor->SensorLabel, *Mt.Bone);
				Mt.Bone.Empty();
				continue;
			}
		}

		// Bone-mounted sensors: World = boneWorld * offset. Keep the bone's own
		// yaw/pitch (so turning the head turns the camera) but zero the roll (the SMPL
		// pelvis rest carries a baked ~-90° roll the FK chain propagates up).
		//
		// The mesh sits yaw-rotated 90° inside the character (SMPL import axis fix —
		// see smpl-ue-axis-fix), so a bone-mounted camera using the raw bone yaw faces
		// sideways, not the character's forward. Apply a fixed +90° yaw correction so
		// fp looks forward while still turning with the head. See smpl-pelvis-rest-roll.
		constexpr float kSMPLAxisYawFix = 90.0f;

		FTransform BoneWorld = SkelMesh->GetBoneTransform(Mt.BoneIndex);
		const bool bHeadFpSensor =
			Mt.Bone.Equals(TEXT("head"), ESearchCase::IgnoreCase) &&
			Mt.Sensor->SensorLabel.EndsWith(TEXT("_fp"), ESearchCase::IgnoreCase);

		if (bHeadFpSensor)
		{
			FRotator HeadControlRot;
			if (ReadHeadControlAngles(SkelMesh, HeadControlRot))
			{
				FVector SensorLocation = BoneWorld.GetLocation();
				const int32 LeftEyeIndex = Skeleton->GetReferenceSkeleton().FindBoneIndex(TEXT("left_eye_smplhf"));
				const int32 RightEyeIndex = Skeleton->GetReferenceSkeleton().FindBoneIndex(TEXT("right_eye_smplhf"));
				if (LeftEyeIndex >= 0 && RightEyeIndex >= 0)
				{
					const FVector LeftEyeLocation = SkelMesh->GetBoneTransform(LeftEyeIndex).GetLocation();
					const FVector RightEyeLocation = SkelMesh->GetBoneTransform(RightEyeIndex).GetLocation();
					SensorLocation = 0.5f * (LeftEyeLocation + RightEyeLocation);
				}

				FRotator SensorRot = GetOwner()->GetActorRotation();
				SensorRot.Pitch += HeadControlRot.Pitch;
				SensorRot.Yaw -= HeadControlRot.Yaw;
				SensorRot.Roll -= HeadControlRot.Roll;

				FTransform HeadControlWorld(SensorRot, SensorLocation, BoneWorld.GetScale3D());
				Mt.Sensor->SetActorTransform(Mt.Sensor->RelativeOffset * HeadControlWorld);
				continue;
			}
		}

		FRotator BoneRot = BoneWorld.GetRotation().Rotator();
		BoneRot.Yaw  += kSMPLAxisYawFix;
		BoneRot.Roll  = 0.0f;
		FTransform FixedBone = BoneWorld;
		FixedBone.SetRotation(BoneRot.Quaternion());

		Mt.Sensor->SetActorTransform(Mt.Sensor->RelativeOffset * FixedBone);
	}
}

void UCaptureManager::LiveViewDump()
{
	// Throttle to ~10fps (every 8 game ticks at 60/80fps) to avoid overhead.
	static int32 TickCounter = 0;
	if ((++TickCounter % 8) != 0)
	{
		return;
	}

	const FString LiveDir = FPaths::ProjectSavedDir() / TEXT("LiveView");
	IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*LiveDir);

	for (const FMountedSensor& Mt : Sensors)
	{
		if (!Mt.Sensor)
		{
			continue;
		}
		ARGBASensorActor* RGB = Cast<ARGBASensorActor>(Mt.Sensor);
		if (!RGB)
		{
			continue;
		}
		if (Mt.Sensor->SensorLabel == TEXT("rgb_fp"))
		{
			RGB->SaveLiveView(LiveDir / TEXT("fp.png"));
		}
		else if (Mt.Sensor->SensorLabel == TEXT("rgb_tp"))
		{
			RGB->SaveLiveView(LiveDir / TEXT("tp.png"));
		}
	}
}

bool UCaptureManager::StartCapture(const FString& OutputDir, int32 MaxFrames)
{
	if (bIsCapturing)
	{
		return false;
	}
	OutputDirCache = OutputDir;
	IPlatformFile::GetPlatformPhysical().CreateDirectoryTree(*OutputDir);

	// Write one read-only snapshot per capture run. Both fp/tp instance sensors
	// observe the same annotated world, so the first valid sensor is sufficient.
	for (const FMountedSensor& Mt : Sensors)
	{
		if (AInstanceSensorActor* InstanceSensor = Cast<AInstanceSensorActor>(Mt.Sensor))
		{
			if (!InstanceSensor->WriteManifest(OutputDir))
			{
				UE_LOG(LogTemp, Error, TEXT("[SimCapture] Capture refused: instance manifest is unavailable"));
				return false;
			}
			if (InstanceSensor->WriteDiagnostics(OutputDir))
			{
				break;
			}
		}
	}

	for (const FMountedSensor& Mt : Sensors)
	{
		if (AVertexSensorActor* VertexSensor = Cast<AVertexSensorActor>(Mt.Sensor))
		{
			if (!VertexSensor->CollectAndSaveFaces(OutputDir))
			{
				UE_LOG(LogTemp,	Error, TEXT("[SimCapture] Capture refused: faces export failed."));
				return false;
			}
			break;
		}
	}

	// Each render target's first annotation capture can contain a one-frame
	// material fallback. Render once per instance camera and discard the data.
	int32 WarmedInstanceSensors = 0;
	for (const FMountedSensor& Mounted : Sensors)
	{
		if (AInstanceSensorActor* InstanceSensor = Cast<AInstanceSensorActor>(Mounted.Sensor))
		{
			FFrameCaptureData Warmup;
			Warmup.FrameId = static_cast<uint64>(GFrameNumber);
			Warmup.SimTime = GetWorld() ? GetWorld()->GetTimeSeconds() : 0.0;
			Warmup.Size = FIntPoint(CaptureWidth, CaptureHeight);
			Warmup.SensorLabel = InstanceSensor->SensorLabel;
			InstanceSensor->CaptureFrame(Warmup);
			++WarmedInstanceSensors;
		}
	}
	FlushRenderingCommands();
	UE_LOG(LogTemp, Log, TEXT("[SimCapture] Warmed %d instance sensors before capture"), WarmedInstanceSensors);

	if (!Writer)
	{
		Writer = new FFrameWriter(OutputDirCache);
	}
	else
	{
		Writer->SetOutputDirectory(OutputDirCache);
	}

	bIsCapturing = true;
	CapturedFrames = 0;
	TargetFrames = MaxFrames > 0 ? MaxFrames : 0;

	UE_LOG(LogTemp, Log, TEXT("[SimCapture] StartCapture -> %s (max=%d)"), *OutputDir, TargetFrames);
	return true;
}

void UCaptureManager::StopCapture()
{
	if (!bIsCapturing)
	{
		return;
	}
	bIsCapturing = false;
	if (Writer)
	{
		Writer->FlushAndWait();
		// CapturedFrames = game ticks; FramesWritten = per-sensor payloads (ticks * #sensors).
		UE_LOG(LogTemp, Log, TEXT("[SimCapture] StopCapture — %d ticks in %d sensors -> %lld sensor-frames written"),
			CapturedFrames, Sensors.Num(), (long long)Writer->GetFramesWritten());
	}
	else
	{
		UE_LOG(LogTemp, Log, TEXT("[SimCapture] StopCapture — %d ticks, no writer"), CapturedFrames);
	}
}

void UCaptureManager::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

	if (!GetOwner() || !GetWorld())
	{
		return;
	}

	const FTransform EgoTransform = GetOwner()->GetActorTransform();

	const bool bHasEgo = IsValid(GetOwner());

	// Sensor pose sync + live-view dump run whenever sensors exist, even while idle
	// (live view must work regardless of capture state).
	if (Sensors.Num() > 0)
	{
		if (bHasEgo)
		{
			UpdateBoneMountedSensors();
		}
		if (bLiveView && bHasEgo)
		{
			LiveViewDump();
		}
	}

	if (!bIsCapturing || Sensors.Num() == 0)
	{
		return;
	}

	// Capture each sensor on this tick. Each sensor writes its own subtree.
	bool bPoseAttached = false;
	for (int32 i = 0; i < Sensors.Num(); ++i)
	{
		ASimCaptureSensorActor* Sensor = Sensors[i].Sensor;
		if (!Sensor) continue;

		// Skeleton viz uses the tp (third-person) RGB view — the ego is visible from
		// behind/beside. Attach the global pose (bones) to that sensor's frame.
		const bool bIsTpRGB = (Sensor->SensorLabel == TEXT("rgb_tp"));

		FFrameCaptureData Out;
		Out.FrameId = (uint64)GFrameNumber;
		Out.SimTime = GetWorld()->GetTimeSeconds();
		Out.Size = FIntPoint(CaptureWidth, CaptureHeight);
		Out.SensorLabel = Sensor->SensorLabel;

		// Global pose is written exactly once per tick (on the tp RGB sensor).
		if (bCapturePose && bHasEgo && !bPoseAttached && bIsTpRGB)
		{
			Out.EgoLocation = GetOwner()->GetActorLocation();
			Out.EgoRotation = GetOwner()->GetActorRotation();
			Out.SensorRelativeTransform = EgoTransform;
			Out.bHasPose = true;
			bPoseAttached = true;

			// Collect the ego skeletal pose (all bones, local + world).
			CaptureSkeletalPose(GetOwner(), Out);

			// Convert the UE skeleton to standard SMPL body params.
			const FVector EgoPosM = GetOwner()->GetActorLocation() * 0.01f; // cm -> m
			SimCaptureSMPL::Compute(Out.Bones, Out.SMPL, EgoPosM);
			SimCaptureSMPL::ComputeSMPLX(Out.Bones, Out.SMPL, EgoPosM);
			Out.bHasSMPL = true;

			// Pack all sensors' intrinsic/extrinsic info for Python-side viz/projection.
			for (const FMountedSensor& Mt : Sensors)
			{
				ASimCaptureSensorActor* CamSensor = Mt.Sensor;
				if (!CamSensor) continue;
				FCameraInfo C;
				// Split label "rgb_tp" -> type "rgb", name "tp".
				CamSensor->SensorLabel.Split(TEXT("_"), &C.Type, &C.Name);
				if (C.Name.IsEmpty()) C.Name = CamSensor->SensorLabel;
				C.FOV = CamSensor->FOV;
				C.Width = CamSensor->CaptureWidth;
				C.Height = CamSensor->CaptureHeight;
				C.Offset = CamSensor->RelativeOffset;
				C.World = CamSensor->GetActorTransform();
				C.Bone = Mt.Bone;
				Out.Sensors.Add(MoveTemp(C));
			}
			Out.bHasSensors = true;
		}

		Sensor->CaptureFrame(Out);

		// Bundle the tp RGB frame + camera for the pose/viz skeleton overlay.
		if (bBoneViz && bIsTpRGB && Out.bHasPose && !Out.bHasViz)
		{
			Out.VizRGB = Out.RGB;
			Out.VizCamTransform = Sensor->GetActorTransform();
			Out.VizFOV = Sensor->FOV;
			Out.VizWidth = Sensor->CaptureWidth;
			Out.VizHeight = Sensor->CaptureHeight;
			Out.bHasViz = true;
		}

		if (Writer)
		{
			Writer->Enqueue(MoveTemp(Out));
		}
	}

	CapturedFrames++;

	if (TargetFrames > 0 && CapturedFrames >= TargetFrames)
	{
		StopCapture();
	}
}
