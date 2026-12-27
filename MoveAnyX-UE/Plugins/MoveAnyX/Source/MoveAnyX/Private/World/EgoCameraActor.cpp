#include "EgoCameraActor.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "GameFramework/Character.h"
#include "Components/SceneComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Animation/Skeleton.h"

AEgoCameraActor::AEgoCameraActor()
{
	PrimaryActorTick.bCanEverTick = false;
}

void AEgoCameraActor::AttachToEgoActor(
	AActor* EgoActor,
	float OffsetX, float OffsetY, float OffsetZ,
	float Pitch, float Yaw, float Roll)
{
	if (!IsValid(EgoActor))
	{
		UE_LOG(LogTemp, Error,
			TEXT("AEgoCameraActor::AttachToEgoActor: EgoActor is null"));
		return;
	}
	if (!IsValid(RootComponent))
	{
		UE_LOG(LogTemp, Error,
			TEXT("AEgoCameraActor::AttachToEgoActor: RootComponent is null"));
		return;
	}

	USceneComponent* EgoRoot = EgoActor->GetRootComponent();
	if (!IsValid(EgoRoot))
	{
		UE_LOG(LogTemp, Error,
			TEXT("AEgoCameraActor::AttachToEgoActor: EgoActor %s has no root"),
			*EgoActor->GetName());
		return;
	}

	// ── UE-native attachment ──────────────────────────────────
	RootComponent->AttachToComponent(
		EgoRoot,
		FAttachmentTransformRules::SnapToTargetNotIncludingScale
	);

	// Relative offset (e.g. head height of 160 cm)
	SetActorRelativeLocation(FVector(OffsetX, OffsetY, OffsetZ));
	SetActorRelativeRotation(FRotator(Pitch, Yaw, Roll));

	UE_LOG(LogTemp, Log,
		TEXT("AEgoCameraActor '%s' attached to %s @ (%.0f, %.0f, %.0f)"),
		*CameraLabel, *EgoActor->GetName(), OffsetX, OffsetY, OffsetZ);
}

void AEgoCameraActor::AttachToEgoBone(AActor* EgoActor, const FString& BoneName,
	float OffsetX, float OffsetY, float OffsetZ)
{
	if (!IsValid(EgoActor) || !IsValid(RootComponent))
	{
		UE_LOG(LogTemp, Error, TEXT("AEgoCameraActor::AttachToEgoBone: bad ego/root"));
		return;
	}
	if (BoneName.IsEmpty())
	{
		AttachToEgoActor(EgoActor, OffsetX, OffsetY, OffsetZ, 0, 0, 0);
		return;
	}
	USkeletalMeshComponent* Mesh = nullptr;
	if (ACharacter* Chr = Cast<ACharacter>(EgoActor))
	{
		Mesh = Chr->GetMesh();
	}
	if (!Mesh)
	{
		Mesh = Cast<USkeletalMeshComponent>(EgoActor->GetComponentByClass<USkeletalMeshComponent>());
	}
	if (!Mesh || !Mesh->GetSkeletalMeshAsset() || !Mesh->GetSkeletalMeshAsset()->GetSkeleton())
	{
		UE_LOG(LogTemp, Error, TEXT("AEgoCameraActor::AttachToEgoBone: no skeletal mesh on %s"), *EgoActor->GetName());
		return;
	}
	const int32 BoneIndex = Mesh->GetSkeletalMeshAsset()->GetSkeleton()
		->GetReferenceSkeleton().FindBoneIndex(*BoneName);
	if (BoneIndex == INDEX_NONE)
	{
		UE_LOG(LogTemp, Error, TEXT("AEgoCameraActor::AttachToEgoBone: bone '%s' not found"), *BoneName);
		return;
	}

	// UE-native attach to the bone: the camera glues to the bone (position + pitch/bob/yaw).
	RootComponent->AttachToComponent(Mesh, FAttachmentTransformRules::SnapToTargetNotIncludingScale, *BoneName);

	// SMPL axis correction (see smpl-pelvis-rest-roll / smpl-ue-axis-fix):
	//   - the pelvis rest carries a baked ~-90° roll the FK chain propagates up to the
	//     head -> zero the roll so fp isn't sideways-tilted
	//   - the mesh sits yaw-rotated 90° inside the character -> offset +90 yaw to look
	//     forward while still turning with the head
	// Reproduce UpdateBoneMountedSensors for a bone-attached view camera: the camera's
	// WORLD rotation should be the head bone's rotation with (yaw += 90, roll = 0).
	// Compute the corrected world rot, then the relative rot that maps boneFrame to it.
	const FQuat BoneFrame = Mesh->GetBoneTransform(BoneIndex).GetRotation();
	FRotator CorrRot = BoneFrame.Rotator();
	CorrRot.Yaw += 90.0f;
	CorrRot.Roll = 0.0f;
	const FQuat Corrected = CorrRot.Quaternion();
	const FRotator Rel = (BoneFrame.Inverse() * Corrected).Rotator();

	SetActorRelativeLocation(FVector(OffsetX, OffsetY, OffsetZ));
	SetActorRelativeRotation(Rel);

	UE_LOG(LogTemp, Log, TEXT("AEgoCameraActor '%s' attached to bone '%s' of %s"),
		*CameraLabel, *BoneName, *EgoActor->GetName());
}

AEgoCameraActor* AEgoCameraActor::SpawnAndAttachToEgoActor(
	UObject* WorldContextObject,
	AActor* EgoActor,
	float OffsetX, float OffsetY, float OffsetZ,
	float Pitch, float Yaw, float Roll,
	FString InCameraLabel)
{
	if (!IsValid(WorldContextObject) || !IsValid(EgoActor))
	{
		UE_LOG(LogTemp, Error,
			TEXT("SpawnAndAttachToEgoActor: invalid parameters"));
		return nullptr;
	}

	UWorld* World = WorldContextObject->GetWorld();
	if (!IsValid(World))
	{
		UE_LOG(LogTemp, Error,
			TEXT("SpawnAndAttachToEgoActor: no valid world"));
		return nullptr;
	}

	FActorSpawnParameters SpawnParams;
	SpawnParams.SpawnCollisionHandlingOverride =
		ESpawnActorCollisionHandlingMethod::AlwaysSpawn;

	AEgoCameraActor* CameraActor = World->SpawnActor<AEgoCameraActor>(
		EgoActor->GetActorLocation(),
		FRotator::ZeroRotator,
		SpawnParams
	);

	if (IsValid(CameraActor))
	{
		CameraActor->CameraLabel = InCameraLabel;
		CameraActor->AttachToEgoActor(
			EgoActor, OffsetX, OffsetY, OffsetZ,
			Pitch, Yaw, Roll);
		UE_LOG(LogTemp, Log,
			TEXT("Spawned AEgoCameraActor '%s' attached to %s"),
			*InCameraLabel, *EgoActor->GetName());
	}
	else
	{
		UE_LOG(LogTemp, Error,
			TEXT("Failed to spawn AEgoCameraActor"));
	}

	return CameraActor;
}

void AEgoCameraActor::DestroyCamera()
{
	if (IsValid(this) && !IsActorBeingDestroyed())
	{
		Destroy();
	}
}
