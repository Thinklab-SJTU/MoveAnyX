#pragma once
#include "CoreMinimal.h"
#include "AnimGraphNode_SkeletalControlBase.h"
#include "AnimNode_EgoHandContact.h"
#include "AnimGraphNode_EgoHandContact.generated.h"

UCLASS()
class UAnimGraphNode_EgoHandContact : public UAnimGraphNode_SkeletalControlBase
{
    GENERATED_BODY()
public:
    UPROPERTY(EditAnywhere, Category="Settings") FAnimNode_EgoHandContact Node;
    virtual FText GetNodeTitle(ENodeTitleType::Type) const override { return FText::FromString(TEXT("Ego World Hand Contacts")); }
    virtual FText GetTooltipText() const override { return FText::FromString(TEXT("Phase-weighted world hand contacts from automatic traversal.")); }
protected:
    virtual const FAnimNode_SkeletalControlBase* GetNode() const override { return &Node; }
};
