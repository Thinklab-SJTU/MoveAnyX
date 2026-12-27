// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "SensorMountActor.h"

#include "Components/SceneCaptureComponent2D.h"
#include "Components/SkeletalMeshComponent.h"
#include "Components/SceneComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "GameFramework/Character.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

namespace
{
const FName CameraDebugMarkerTag(TEXT("FirstPersonCameraDebugMarker"));

UStaticMeshComponent* AddCameraDebugMesh(
	AActor* Owner,
	USceneComponent* Parent,
	UStaticMesh* Mesh,
	UMaterialInterface* Material,
	const FVector& RelativeLocation,
	const FVector& RelativeScale)
{
	UStaticMeshComponent* Component = NewObject<UStaticMeshComponent>(Owner);
	Component->ComponentTags.Add(CameraDebugMarkerTag);
	Component->SetupAttachment(Parent);
	Component->SetStaticMesh(Mesh);
	Component->SetRelativeLocation(RelativeLocation);
	Component->SetRelativeScale3D(RelativeScale);
	Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Component->SetGenerateOverlapEvents(false);
	Component->SetCastShadow(false);
	Component->SetReceivesDecals(false);
	if (Material)
	{
		Component->SetMaterial(0, Material);
	}
	Owner->AddInstanceComponent(Component);
	Component->RegisterComponent();
	return Component;
}

void AddFirstPersonCameraDebugMarker(AActor* SensorActor)
{
	if (!IsValid(SensorActor) || SensorActor->Tags.Contains(CameraDebugMarkerTag))
	{
		return;
	}
	USceneComponent* SensorRoot = SensorActor->GetRootComponent();
	if (!IsValid(SensorRoot))
	{
		return;
	}
	SensorActor->Tags.Add(CameraDebugMarkerTag);
	USceneComponent* MarkerRoot = NewObject<USceneComponent>(SensorActor);
	MarkerRoot->ComponentTags.Add(CameraDebugMarkerTag);
	MarkerRoot->SetupAttachment(SensorRoot);
	// G1's skeletal hierarchy carries a large import scale. Inherit only the
	// camera location and rotation so debug dimensions remain real centimetres.
	MarkerRoot->SetAbsolute(false, false, true);
	MarkerRoot->SetRelativeTransform(FTransform::Identity);
	SensorActor->AddInstanceComponent(MarkerRoot);
	MarkerRoot->RegisterComponent();

	UStaticMesh* SphereMesh = LoadObject<UStaticMesh>(
		nullptr, TEXT("/Engine/BasicShapes/Sphere.Sphere"));
	UStaticMesh* CubeMesh = LoadObject<UStaticMesh>(
		nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
	UMaterialInterface* BaseMaterial = LoadObject<UMaterialInterface>(
		nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
	if (!SphereMesh || !CubeMesh)
	{
		return;
	}

	UMaterialInstanceDynamic* OriginMaterial = BaseMaterial
		? UMaterialInstanceDynamic::Create(BaseMaterial, SensorActor)
		: nullptr;
	UMaterialInstanceDynamic* DirectionMaterial = BaseMaterial
		? UMaterialInstanceDynamic::Create(BaseMaterial, SensorActor)
		: nullptr;
	if (OriginMaterial)
	{
		OriginMaterial->SetVectorParameterValue(
			TEXT("Color"), FLinearColor(1.0f, 0.08f, 0.01f));
	}
	if (DirectionMaterial)
	{
		DirectionMaterial->SetVectorParameterValue(
			TEXT("Color"), FLinearColor(0.0f, 0.85f, 1.0f));
	}

	// The sensor's optical axis is local +X. Orange is the optical centre;
	// cyan runs from the lens towards a larger endpoint in the look direction.
	AddCameraDebugMesh(
		SensorActor, MarkerRoot, SphereMesh, OriginMaterial,
		FVector::ZeroVector, FVector(0.20f));
	AddCameraDebugMesh(
		SensorActor, MarkerRoot, CubeMesh, DirectionMaterial,
		FVector(55.0f, 0.0f, 0.0f), FVector(0.90f, 0.05f, 0.05f));
	AddCameraDebugMesh(
		SensorActor, MarkerRoot, SphereMesh, DirectionMaterial,
		FVector(105.0f, 0.0f, 0.0f), FVector(0.14f));

	// Do not contaminate the first-person image with its own marker. Other
	// scene-capture cameras still render these components normally.
	TArray<USceneCaptureComponent2D*> CaptureComponents;
	SensorActor->GetComponents<USceneCaptureComponent2D>(CaptureComponents);
	for (USceneCaptureComponent2D* CaptureComponent : CaptureComponents)
	{
		if (IsValid(CaptureComponent))
		{
			CaptureComponent->HideActorComponents(SensorActor);
		}
	}
}
}

ASensorMountActor::ASensorMountActor()
{
	PrimaryActorTick.bCanEverTick = false;
}

USkeletalMeshComponent* ASensorMountActor::ResolveSkeletalMesh(
	AActor* InTargetActor, const FName InComponentName) const
{
	if (!IsValid(InTargetActor)) return nullptr;
	TArray<USkeletalMeshComponent*> Components;
	InTargetActor->GetComponents(Components);
	if (!InComponentName.IsNone())
	{
		for (USkeletalMeshComponent* Component : Components)
		{
			if (IsValid(Component) && (Component->GetFName() == InComponentName ||
				Component->GetPathName(InTargetActor).Contains(InComponentName.ToString())))
			{
				return Component;
			}
		}
		return nullptr;
	}
	if (const ACharacter* Character = Cast<ACharacter>(InTargetActor))
	{
		return Character->GetMesh();
	}
	return Components.Num() > 0 ? Components[0] : nullptr;
}

bool ASensorMountActor::ConfigureBoneMount(
	AActor* InSensorActor,
	AActor* InTargetActor,
	const FName InComponentName,
	const FName InBoneName,
	const FVector InOffsetLocation,
	const FRotator InOffsetRotation,
	const bool bInApplySMPLAxisCorrection,
	const bool bInUseHeadEyeMidpoint)
{
	USkeletalMeshComponent* Mesh = ResolveSkeletalMesh(InTargetActor, InComponentName);
	if (!IsValid(InSensorActor) || !IsValid(Mesh) || Mesh->GetBoneIndex(InBoneName) == INDEX_NONE)
	{
		return false;
	}
	SensorActor = InSensorActor;
	TargetActor = InTargetActor;
	SkeletalMesh = Mesh;
	BoneName = InBoneName;
	RelativeOffset = FTransform(InOffsetRotation, InOffsetLocation);
	bApplySMPLAxisCorrection = bInApplySMPLAxisCorrection;
	bUseHeadEyeMidpoint = bInUseHeadEyeMidpoint;
	AActor* Sensor = SensorActor.Get();
	if (!IsValid(Sensor)) return false;
	USceneComponent* SensorRoot = Sensor->GetRootComponent();
	if (!IsValid(SensorRoot)) return false;

	const int32 BoneIndex = Mesh->GetBoneIndex(BoneName);
	if (BoneIndex == INDEX_NONE) return false;
	const bool bActorAlignedHeadMount =
		BoneName.IsEqual(TEXT("head_link"), ENameCase::IgnoreCase) ||
		BoneName.IsEqual(TEXT("d435_link"), ENameCase::IgnoreCase);
	// GetBoneTransform is used only for the one-time orientation correction.
	// Its translation/scale can be in component space (and can include the
	// SMPL mesh scale), so never use it to derive the attached sensor position.
	const FQuat BoneRotation = Mesh->GetBoneTransform(BoneIndex).GetRotation();

	// The sensor itself is the native child of the skeletal mesh.  This is the
	// same transform hierarchy used by the original EgoCameraActor; this helper
	// only computes the initial relative correction and then never ticks.
	SensorRoot->AttachToComponent(
		Mesh,
		FAttachmentTransformRules::SnapToTargetNotIncludingScale,
		BoneName);

	FQuat Correction = FQuat::Identity;
	if (bApplySMPLAxisCorrection)
	{
		// Match the historical EgoCameraActor implementation: attach first,
		// then apply one relative correction.  This avoids accumulating +90 yaw
		// (or roll) every frame while the animation updates the parent bone.
		FRotator Rotation = BoneRotation.Rotator();
		Rotation.Yaw += 90.0f;
		Rotation.Roll = 0.0f;
		Correction = BoneRotation.Inverse() * Rotation.Quaternion();
	}

	if (bActorAlignedHeadMount)
	{
		// G1's head_link origin is at the torso base; d435_link is the actual
		// forward-facing head camera joint. Keep the native socket location and
		// solve rotation in mesh-component space so the later -90 degree G1 mesh
		// basis correction cannot rotate the camera a second time.
		const FTransform BoneComponentTransform = Mesh->GetSocketTransform(
			BoneName, ERelativeTransformSpace::RTS_Component);
		const FQuat DesiredComponentRotation = InOffsetRotation.Quaternion();
		const FQuat RelativeCameraRotation = (
			BoneComponentTransform.GetRotation().Inverse() *
			DesiredComponentRotation).GetNormalized();
		SensorRoot->SetRelativeLocation(
			InOffsetLocation, false, nullptr, ETeleportType::TeleportPhysics);
		SensorRoot->SetRelativeRotation(
			RelativeCameraRotation, false, nullptr, ETeleportType::TeleportPhysics);
		SensorRoot->SetRelativeScale3D(FVector::OneVector);
		if (FParse::Param(FCommandLine::Get(), TEXT("ShowFirstPersonCameraDebugMarker")))
		{
			AddFirstPersonCameraDebugMarker(Sensor);
		}
		UE_LOG(LogTemp, Display,
			TEXT("[SensorMount] G1 camera bone=%s componentLoc=%s sensorRel=%s"),
			*BoneName.ToString(),
			*BoneComponentTransform.GetLocation().ToString(),
			*SensorRoot->GetRelativeLocation().ToString());
		return true;
	}

	// UE 5.8 can expose a skeletal socket's initial relative translation in
	// reference units for scaled SMPL meshes.  Correct that one initial solve in
	// world space, while retaining the native attachment for all later frames.
	FVector MountWorldLocation = Mesh->GetBoneLocation(BoneName, EBoneSpaces::WorldSpace);
	if (bUseHeadEyeMidpoint && BoneName.IsEqual(TEXT("head"), ENameCase::IgnoreCase))
	{
		// The SMPL-X head joint sits near the centre of the skull. A camera placed
		// there sees the two eye meshes through UE's near clipping plane whenever
		// an animation pitches the head down (push/pull made this especially
		// visible). Use the actual binocular midpoint as the native attachment
		// position. Because the sensor remains attached to the head bone, the
		// resulting relative translation continues to follow every evaluated pose.
		const FName LeftEyeName(TEXT("left_eye_smplhf"));
		const FName RightEyeName(TEXT("right_eye_smplhf"));
		if (Mesh->GetBoneIndex(LeftEyeName) != INDEX_NONE &&
			Mesh->GetBoneIndex(RightEyeName) != INDEX_NONE)
		{
			MountWorldLocation = 0.5f * (
				Mesh->GetBoneLocation(LeftEyeName, EBoneSpaces::WorldSpace) +
				Mesh->GetBoneLocation(RightEyeName, EBoneSpaces::WorldSpace));
		}
	}
	// G1's head_link uses a robotics joint basis rather than a camera basis.  A
	// raw socket attachment therefore rolls the image by a quarter turn and puts
	// the lens at the low joint origin.  Initialize this mount in the character's
	// forward/up frame; native bone attachment still carries all later head motion.
	const FVector DesiredWorldLocation =
		MountWorldLocation + BoneRotation.RotateVector(InOffsetLocation);
	SensorRoot->SetWorldLocation(DesiredWorldLocation, false, nullptr, ETeleportType::TeleportPhysics);
	FQuat DesiredWorldRotation;
	DesiredWorldRotation = (BoneRotation * Correction
		* InOffsetRotation.Quaternion()).GetNormalized();
	SensorRoot->SetWorldRotation(DesiredWorldRotation, false, nullptr, ETeleportType::TeleportPhysics);
	SensorRoot->SetRelativeScale3D(FVector::OneVector);
	UE_LOG(LogTemp, Display, TEXT("[SensorMount] native bone=%s mesh=%s meshLoc=%s boneLoc=%s sensorLoc=%s rel=%s"),
		*BoneName.ToString(), *Mesh->GetOwner()->GetName(), *Mesh->GetComponentLocation().ToString(),
		*Mesh->GetBoneLocation(BoneName, EBoneSpaces::WorldSpace).ToString(),
		*SensorRoot->GetComponentLocation().ToString(), *SensorRoot->GetRelativeLocation().ToString());
	return true;
}
