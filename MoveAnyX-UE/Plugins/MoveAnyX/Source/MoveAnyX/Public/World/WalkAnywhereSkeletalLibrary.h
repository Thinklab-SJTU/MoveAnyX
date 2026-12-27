#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "WalkAnywhereSkeletalLibrary.generated.h"

class USkeletalMesh;

UCLASS()
class MOVEANYX_API UWalkAnywhereSkeletalLibrary : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintPure, Category="WalkAnywhere|Skeletal")
    static FTransform GetReferenceBoneTransform(
        const USkeletalMesh* SkeletalMesh, FName BoneName);
};
