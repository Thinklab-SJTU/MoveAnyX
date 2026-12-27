// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "InteractionCollisionDebugLibrary.h"
#include "HumanoidRig.h"
#include "Engine/SkeletalMesh.h"

#include "Components/SkeletalMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "Engine/StaticMesh.h"
#include "GameFramework/Actor.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

namespace
{
	using FJsonArray = TArray<TSharedPtr<FJsonValue>>;

	FJsonArray VectorArray(const FVector& Value)
	{
		return {MakeShared<FJsonValueNumber>(Value.X),
			MakeShared<FJsonValueNumber>(Value.Y),
			MakeShared<FJsonValueNumber>(Value.Z)};
	}

	TSharedPtr<FJsonObject> TransformObject(const FTransform& Value)
	{
		const FQuat Rotation = Value.GetRotation();
		TSharedPtr<FJsonObject> Object = MakeShared<FJsonObject>();
		Object->SetArrayField(TEXT("translation"), VectorArray(Value.GetTranslation()));
		Object->SetArrayField(TEXT("rotation"), {
			MakeShared<FJsonValueNumber>(Rotation.X),
			MakeShared<FJsonValueNumber>(Rotation.Y),
			MakeShared<FJsonValueNumber>(Rotation.Z),
			MakeShared<FJsonValueNumber>(Rotation.W)});
		Object->SetArrayField(TEXT("scale"), VectorArray(Value.GetScale3D()));
		return Object;
	}

	void AddShape(FJsonArray& OutShapes, const FString& Id,
		const FString& Category, const FString& Component,
		const TArray<FVector>& Vertices)
	{
		if (Vertices.IsEmpty()) return;
		TSharedPtr<FJsonObject> Shape = MakeShared<FJsonObject>();
		Shape->SetStringField(TEXT("id"), Id);
		Shape->SetStringField(TEXT("category"), Category);
		Shape->SetStringField(TEXT("component"), Component);
		FJsonArray JsonVertices;
		JsonVertices.Reserve(Vertices.Num());
		for (const FVector& Vertex : Vertices)
		{
			JsonVertices.Add(MakeShared<FJsonValueArray>(VectorArray(Vertex)));
		}
		Shape->SetArrayField(TEXT("vertices"), MoveTemp(JsonVertices));
		OutShapes.Add(MakeShared<FJsonValueObject>(Shape));
	}

	void AddAggregate(FJsonArray& Shapes, const FString& Prefix,
		const FString& Category, const FString& Component,
		const FKAggregateGeom& Geometry)
	{
		for (int32 Index = 0; Index < Geometry.BoxElems.Num(); ++Index)
		{
			const FKBoxElem& Box = Geometry.BoxElems[Index];
			TArray<FVector> Vertices;
			const FVector Half(Box.X * 0.5, Box.Y * 0.5, Box.Z * 0.5);
			for (const float Z : {-1.0f, 1.0f})
			for (const float Y : {-1.0f, 1.0f})
			for (const float X : {-1.0f, 1.0f})
			{
				Vertices.Add(Box.GetTransform().TransformPosition(
					FVector(X * Half.X, Y * Half.Y, Z * Half.Z)));
			}
			AddShape(Shapes, FString::Printf(TEXT("%s:box:%d"), *Prefix, Index),
				Category, Component, Vertices);
		}
		for (int32 Index = 0; Index < Geometry.ConvexElems.Num(); ++Index)
		{
			const FKConvexElem& Convex = Geometry.ConvexElems[Index];
			TArray<FVector> Vertices;
			Vertices.Reserve(Convex.VertexData.Num());
			for (const FVector& Vertex : Convex.VertexData)
			{
				Vertices.Add(Convex.GetTransform().TransformPosition(Vertex));
			}
			AddShape(Shapes, FString::Printf(TEXT("%s:convex:%d"), *Prefix, Index),
				Category, Component, Vertices);
		}
		for (int32 Index = 0; Index < Geometry.SphereElems.Num(); ++Index)
		{
			const FKSphereElem& Sphere = Geometry.SphereElems[Index];
			TArray<FVector> Vertices;
			for (int32 Ring = -2; Ring <= 2; ++Ring)
			{
				const float Latitude = Ring * PI / 4.0f;
				for (int32 Step = 0; Step < 16; ++Step)
				{
					const float Longitude = Step * 2.0f * PI / 16.0f;
					Vertices.Add(Sphere.GetTransform().TransformPosition(
						Sphere.Radius * FVector(
							FMath::Cos(Latitude) * FMath::Cos(Longitude),
							FMath::Cos(Latitude) * FMath::Sin(Longitude),
							FMath::Sin(Latitude))));
				}
			}
			AddShape(Shapes, FString::Printf(TEXT("%s:sphere:%d"), *Prefix, Index),
				Category, Component, Vertices);
		}
	}

	void AddStaticDefinitions(FJsonArray& Shapes, AActor* Actor,
		const FString& Category)
	{
		if (!IsValid(Actor)) return;
		TInlineComponentArray<UStaticMeshComponent*> Components;
		Actor->GetComponents(Components);
		for (const UStaticMeshComponent* Component : Components)
		{
			const UStaticMesh* Mesh = Component ? Component->GetStaticMesh() : nullptr;
			const UBodySetup* Setup = Mesh ? Mesh->GetBodySetup() : nullptr;
			if (!Setup) continue;
			const FString Name = Component->GetName();
			AddAggregate(Shapes, Category + TEXT(":") + Name,
				Category, Name, Setup->AggGeom);
		}
	}

	struct FHandBones
	{
		const FReferenceSkeleton& Bones;
		int32 Left, Right;
		explicit FHandBones(const USkeletalMesh& Mesh) : Bones(Mesh.GetRefSkeleton()),
			Left(Bones.FindBoneIndex(HumanoidRig::ResolveBone(Mesh, TEXT("left_wrist")))),
			Right(Bones.FindBoneIndex(HumanoidRig::ResolveBone(Mesh, TEXT("right_wrist")))) {}
		bool Contains(FName Bone) const
		{
			const int32 Index = Bones.FindBoneIndex(Bone);
			return Index != INDEX_NONE && (Index == Left || Index == Right
				|| (Left != INDEX_NONE && Bones.BoneIsChildOf(Index, Left))
				|| (Right != INDEX_NONE && Bones.BoneIsChildOf(Index, Right)));
		}
	};

	void AddSkeletalDefinitions(FJsonArray& Shapes, AActor* Humanoid)
	{
		const USkeletalMeshComponent* Mesh = IsValid(Humanoid)
			? Humanoid->FindComponentByClass<USkeletalMeshComponent>() : nullptr;
		const UPhysicsAsset* Asset = Mesh ? Mesh->GetPhysicsAsset() : nullptr;
		if (!Asset || !Mesh->GetSkeletalMeshAsset()) return;
		const FHandBones Hands(*Mesh->GetSkeletalMeshAsset());
		for (const TObjectPtr<USkeletalBodySetup>& Setup : Asset->SkeletalBodySetups)
		{
			if (!Setup || !Hands.Contains(Setup->BoneName)) continue;
			const FString Bone = Setup->BoneName.ToString();
			AddAggregate(Shapes, TEXT("hand:") + Bone,
				TEXT("hand"), Bone, Setup->AggGeom);
		}
	}

	void AddFrameShape(FJsonArray& Shapes, const FString& Id,
		const FTransform& Transform, const bool bEnabled,
		const bool bSimulated)
	{
		TSharedPtr<FJsonObject> Shape = MakeShared<FJsonObject>();
		Shape->SetStringField(TEXT("id"), Id);
		Shape->SetBoolField(TEXT("enabled"), bEnabled);
		Shape->SetBoolField(TEXT("simulated"), bSimulated);
		Shape->SetObjectField(TEXT("transform"), TransformObject(Transform));
		Shapes.Add(MakeShared<FJsonValueObject>(Shape));
	}

	void AddStaticFrame(FJsonArray& Shapes, AActor* Actor,
		const FString& Category)
	{
		if (!IsValid(Actor)) return;
		const UPrimitiveComponent* Root = Cast<UPrimitiveComponent>(Actor->GetRootComponent());
		const bool bSimulated = Root && Root->IsSimulatingPhysics();
		TInlineComponentArray<UStaticMeshComponent*> Components;
		Actor->GetComponents(Components);
		for (const UStaticMeshComponent* Component : Components)
		{
			const UStaticMesh* Mesh = Component ? Component->GetStaticMesh() : nullptr;
			const UBodySetup* Setup = Mesh ? Mesh->GetBodySetup() : nullptr;
			if (!Setup) continue;
			const FString Prefix = Category + TEXT(":") + Component->GetName();
			const ECollisionEnabled::Type CollisionMode = Component->GetCollisionEnabled();
			const bool bEnabled = CollisionMode != ECollisionEnabled::NoCollision
				&& (bSimulated || CollisionMode == ECollisionEnabled::QueryOnly);
			for (int32 Index = 0; Index < Setup->AggGeom.BoxElems.Num(); ++Index)
			{
				AddFrameShape(Shapes, FString::Printf(TEXT("%s:box:%d"),
					*Prefix, Index), Component->GetComponentTransform(),
					bEnabled, bSimulated);
			}
			for (int32 Index = 0; Index < Setup->AggGeom.ConvexElems.Num(); ++Index)
			{
				AddFrameShape(Shapes, FString::Printf(TEXT("%s:convex:%d"),
					*Prefix, Index), Component->GetComponentTransform(),
					bEnabled, bSimulated);
			}
			for (int32 Index = 0; Index < Setup->AggGeom.SphereElems.Num(); ++Index)
			{
				AddFrameShape(Shapes, FString::Printf(TEXT("%s:sphere:%d"),
					*Prefix, Index), Component->GetComponentTransform(),
					bEnabled, bSimulated);
			}
		}
	}

	void AddSkeletalFrame(FJsonArray& Shapes, AActor* Humanoid)
	{
		const USkeletalMeshComponent* Mesh = IsValid(Humanoid)
			? Humanoid->FindComponentByClass<USkeletalMeshComponent>() : nullptr;
		const UPhysicsAsset* Asset = Mesh ? Mesh->GetPhysicsAsset() : nullptr;
		if (!Asset || !Mesh->GetSkeletalMeshAsset()) return;
		const FHandBones Hands(*Mesh->GetSkeletalMeshAsset());
		for (const TObjectPtr<USkeletalBodySetup>& Setup : Asset->SkeletalBodySetups)
		{
			if (!Setup || !Hands.Contains(Setup->BoneName)) continue;
			const int32 BoneIndex = Mesh->GetBoneIndex(Setup->BoneName);
			if (BoneIndex == INDEX_NONE) continue;
			const FBodyInstance* Body = Mesh->GetBodyInstance(Setup->BoneName);
			const bool bEnabled = Body && Body->GetShapeCollisionEnabled(0) == ECollisionEnabled::QueryAndPhysics;
			const FString Prefix = TEXT("hand:") + Setup->BoneName.ToString();
			const FTransform Transform = Mesh->GetBoneTransform(
				Setup->BoneName, ERelativeTransformSpace::RTS_World);
			for (int32 Index = 0; Index < Setup->AggGeom.ConvexElems.Num(); ++Index)
			{
				AddFrameShape(Shapes, FString::Printf(TEXT("%s:convex:%d"),
					*Prefix, Index), Transform, bEnabled, false);
			}
		}
	}

	FString SerializeShapes(const FJsonArray& Shapes)
	{
		TSharedPtr<FJsonObject> Root = MakeShared<FJsonObject>();
		Root->SetArrayField(TEXT("shapes"), Shapes);
		FString Output;
		const TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&Output);
		FJsonSerializer::Serialize(Root.ToSharedRef(), Writer);
		return Output;
	}
}

FString UInteractionCollisionDebugLibrary::GetShapeDefinitions(
	AActor* Humanoid, AActor* PushTarget, AActor* PullTarget)
{
	FJsonArray Shapes;
	AddStaticDefinitions(Shapes, PushTarget, TEXT("push"));
	AddStaticDefinitions(Shapes, PullTarget, TEXT("pull"));
	AddSkeletalDefinitions(Shapes, Humanoid);
	return SerializeShapes(Shapes);
}

FString UInteractionCollisionDebugLibrary::GetShapeFrame(
	AActor* Humanoid, AActor* PushTarget, AActor* PullTarget)
{
	FJsonArray Shapes;
	AddStaticFrame(Shapes, PushTarget, TEXT("push"));
	AddStaticFrame(Shapes, PullTarget, TEXT("pull"));
	AddSkeletalFrame(Shapes, Humanoid);
	return SerializeShapes(Shapes);
}
