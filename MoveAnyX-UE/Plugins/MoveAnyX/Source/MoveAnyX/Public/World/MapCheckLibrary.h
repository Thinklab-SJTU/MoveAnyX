#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "MapCheckLibrary.generated.h"

USTRUCT(BlueprintType)
struct MOVEANYX_API FMapCheckReport
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly) bool bValid = false;
	UPROPERTY(BlueprintReadOnly) FString MapName;
	UPROPERTY(BlueprintReadOnly) int32 NavigationDataCount = 0;
	UPROPERTY(BlueprintReadOnly) int32 NavigationBoundsCount = 0;
	UPROPERTY(BlueprintReadOnly) float MaximumSurfaceOffset = 0.0f;
	UPROPERTY(BlueprintReadOnly) TArray<FString> Errors;
	UPROPERTY(BlueprintReadOnly) TArray<FString> Warnings;
};

UCLASS()
class MOVEANYX_API UMapCheckLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	UFUNCTION(BlueprintCallable, Category = "World|MapCheck")
	static FMapCheckReport CheckCurrentMap(UWorld* World, bool bBuildNavigation = false);

	UFUNCTION(BlueprintCallable, Category = "World|MapCheck")
	static FMapCheckReport FixCurrentMap(UWorld* World);
};
