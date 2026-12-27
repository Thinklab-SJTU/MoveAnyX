#pragma once
#include "Commandlets/Commandlet.h"
#include "EgoLocomotionSetupCommandlet.generated.h"

UCLASS()
class UEgoLocomotionSetupCommandlet : public UCommandlet
{
    GENERATED_BODY()
public:
    UEgoLocomotionSetupCommandlet();
    virtual int32 Main(const FString& Params) override;
    UFUNCTION(BlueprintCallable, Category="Locomotion|Setup")
    static bool InstallJumpForwardAssets();
    UFUNCTION(BlueprintCallable, Category="Locomotion|Setup")
    static bool InstallVaultTwoHandAssets();
};
