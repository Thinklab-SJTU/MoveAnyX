// Shared collision-surface queries for carry planning and runtime contact.
#pragma once
#include "CoreMinimal.h"

class AActor;
struct FCarryInteractionSpec;

namespace CarryGrasp
{
struct FContacts
{
	FVector Points[2];
	FVector Normals[2]; // Outward surface normals; palms face the opposite way.
};

bool TraceSurface(AActor* Target, const FVector& Start, const FVector& End, FHitResult& Hit);
bool FindContacts(AActor* Target, AActor* Humanoid, const FVector& Forward,
	const FCarryInteractionSpec& Spec, FContacts& Out);
}
