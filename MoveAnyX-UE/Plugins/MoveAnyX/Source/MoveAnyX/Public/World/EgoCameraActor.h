// Native UE camera with deterministic actor and skeletal attachments.
#pragma once

#include "CoreMinimal.h"
#include "Camera/CameraActor.h"
#include "EgoCameraActor.generated.h"

UCLASS()
class MOVEANYX_API AEgoCameraActor : public ACameraActor
{
	GENERATED_BODY()

public:
	AEgoCameraActor();

	/** Human-readable label (set from SpawnEgoCamera console command). */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "EgoCam")
	FString CameraLabel;

	/** Attach this camera to the root component of an ego actor.
	 *  After this call the camera follows the ego through UE's transform
	 *  hierarchy — no per-frame sync needed. */
	UFUNCTION(BlueprintCallable, Category = "EgoCam")
	void AttachToEgoActor(AActor* EgoActor,
		float OffsetX = 0.0f, float OffsetY = 0.0f, float OffsetZ = 160.0f,
		float Pitch = 0.0f, float Yaw = 0.0f, float Roll = 0.0f);

	/** Attach this camera to a named BONE of an ego character's skeletal mesh. UE follows
	 *  the bone automatically (position + pitch/bob/yaw). Applies the SMPL axis fixes so the
	 *  view faces forward/level (mesh is yaw-rotated 90° inside the character; pelvis rest
	 *  carries a baked roll) — same as the bone-mounted SimCapture sensors. `Offset` is
	 *  relative to the bone frame. */
	UFUNCTION(BlueprintCallable, Category = "EgoCam")
	void AttachToEgoBone(AActor* EgoActor, const FString& BoneName,
		float OffsetX = 0.0f, float OffsetY = 0.0f, float OffsetZ = 0.0f);

	/** Spawn an AEgoCameraActor in the world and attach it to an ego actor.
	 *  Returns the spawned actor (nullptr on failure). */
	UFUNCTION(BlueprintCallable, Category = "EgoCam",
		meta = (WorldContext = "WorldContextObject"))
	static AEgoCameraActor* SpawnAndAttachToEgoActor(
		UObject* WorldContextObject,
		AActor* EgoActor,
		float OffsetX = 0.0f, float OffsetY = 0.0f, float OffsetZ = 160.0f,
		float Pitch = 0.0f, float Yaw = 0.0f, float Roll = 0.0f,
		FString NewLabel = TEXT(""));

	/** Remove this camera actor from the world. */
	UFUNCTION(BlueprintCallable, Category = "EgoCam")
	void DestroyCamera();
};
