#pragma once

#include "CoreMinimal.h"

class ACharacter;

// Shared movement policy for ordinary and interaction navigation. The caller
// owns path selection and animation, while CharacterMovement owns path yaw.
namespace HumanoidPathMovement
{
	SIMCAPTURE_API void ConfigureFacing(ACharacter& Character);
	SIMCAPTURE_API void Configure(ACharacter& Character, float SpeedCmPerSecond);
}
