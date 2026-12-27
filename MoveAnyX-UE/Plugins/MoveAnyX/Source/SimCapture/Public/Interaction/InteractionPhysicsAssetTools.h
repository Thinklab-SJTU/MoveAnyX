// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "InteractionPhysicsAssetTools.generated.h"

class UPhysicsAsset;
class USkeletalMesh;
class USkeletalMeshComponent;

/** Runtime hand collision for native interactions and editor generation of physics assets. */
UCLASS()
class SIMCAPTURE_API UInteractionPhysicsAssetTools : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Use the mesh's assigned hand bodies or build kinematic hulls from its own skin. */
	static UPhysicsAsset* ResolveHandCollision(USkeletalMeshComponent& Mesh, FName LeftWrist, FName RightWrist);

#if WITH_EDITOR
	/** Replaces bodies in a dedicated asset; never alters the source skeletal mesh. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Physics")
	static bool RegenerateFinePhysicsAsset(
		UPhysicsAsset* Asset, USkeletalMesh* Mesh, FString& OutReport);
#endif
};
