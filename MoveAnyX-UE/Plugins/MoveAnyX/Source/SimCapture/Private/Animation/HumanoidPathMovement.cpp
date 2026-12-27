#include "HumanoidPathMovement.h"

#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"

void HumanoidPathMovement::ConfigureFacing(ACharacter& Character)
{
	UCharacterMovementComponent* Movement = Character.GetCharacterMovement();
	if (!Movement) return;

	Character.bUseControllerRotationYaw = false;
	Movement->bOrientRotationToMovement = true;
	Movement->RotationRate = FRotator(0.0f, 180.0f, 0.0f);
}

void HumanoidPathMovement::Configure(ACharacter& Character, float SpeedCmPerSecond)
{
	UCharacterMovementComponent* Movement = Character.GetCharacterMovement();
	if (!Movement) return;

	Movement->MaxWalkSpeed = FMath::Max(0.0f, SpeedCmPerSecond);
	Movement->MaxAcceleration = Movement->MaxWalkSpeed * 8.0f;
	Movement->bRunPhysicsWithNoController = true;
	Movement->SetMovementMode(MOVE_Walking);
	Character.SetActorEnableCollision(true);
	Movement->GravityScale = 1.0f;
	ConfigureFacing(Character);
	Movement->Activate(true);
}
