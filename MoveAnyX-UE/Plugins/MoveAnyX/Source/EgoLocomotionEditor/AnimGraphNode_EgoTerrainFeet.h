#pragma once

#include "AnimGraphNode_SkeletalControlBase.h"
#include "AnimNode_EgoTerrainFeet.h"
#include "AnimGraphNode_EgoTerrainFeet.generated.h"

UCLASS()
class UAnimGraphNode_EgoTerrainFeet : public UAnimGraphNode_SkeletalControlBase
{
    GENERATED_BODY()
public:
    UPROPERTY(EditAnywhere, Category="Settings") FAnimNode_EgoTerrainFeet Node;
    virtual FText GetNodeTitle(ENodeTitleType::Type) const override
    {
        return NSLOCTEXT("EgoTerrain", "FootContactTitle", "Ego Terrain Foot Contacts");
    }
protected:
    virtual const FAnimNode_SkeletalControlBase* GetNode() const override { return &Node; }
};
