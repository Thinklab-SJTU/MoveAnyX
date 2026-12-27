#include "EgoLocomotionSetupCommandlet.h"
#include "Algo/MinElement.h"
#include "TwoBoneIK.h"
#include "EgoLocomotionCatalog.h"
#include "../MoveAnyX/HumanoidLocomotionLibrary.h"
#include "../MoveAnyX/NavigationFootSurface.h"
#include "Engine/SimpleConstructionScript.h"
#include "Engine/SCS_Node.h"
#include "Animation/AnimBlueprint.h"
#include "AnimGraphNode_Base.h"
#include "AnimGraphNode_Root.h"
#include "AnimGraphNode_LocalToComponentSpace.h"
#include "AnimGraphNode_ComponentToLocalSpace.h"
#include "AnimGraphNode_EgoHandContact.h"
#include "AnimGraphNode_EgoTerrainFeet.h"
#include "EgoTerrainAnimInstance.h"
#include "Factories/AnimBlueprintFactory.h"
#include "Dom/JsonObject.h"
#include "JsonObjectConverter.h"
#include "Serialization/JsonSerializer.h"
#include "EdGraph/EdGraph.h"
#include "Kismet2/BlueprintEditorUtils.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "AnimGraphNode_MotionMatching.h"
#include "AnimGraphNode_PoseSearchHistoryCollector.h"
#include "AnimGraphNode_Slot.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "Animation/AnimData/IAnimationDataController.h"
#include "Animation/AnimData/IAnimationDataModel.h"
#include "AssetRegistry/AssetRegistryModule.h"
#include "Kismet2/KismetEditorUtilities.h"
#include "KismetCompiler.h"
#include "Misc/PackageName.h"
#include "PoseSearch/PoseSearchDatabase.h"
#include "PoseSearch/PoseSearchDerivedData.h"
#include "PoseSearch/PoseSearchFeatureChannel_Pose.h"
#include "PoseSearch/PoseSearchFeatureChannel_Position.h"
#include "PoseSearch/PoseSearchFeatureChannel_Velocity.h"
#include "PoseSearch/PoseSearchFeatureChannel_Trajectory.h"
#include "PoseSearch/PoseSearchSchema.h"
#include "UObject/SavePackage.h"
#include "Builders/CubeBuilder.h"
#include "Engine/StaticMeshActor.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/DirectionalLight.h"
#include "FileHelpers.h"
#include "NavMesh/NavMeshBoundsVolume.h"
#include "NavigationSystem.h"
#include "Editor.h"
#include "Subsystems/EditorAssetSubsystem.h"
#include "Misc/AutomationTest.h"
#include "EngineUtils.h"

namespace
{
bool CreateTestMap()
{
    UWorld* World = UEditorLoadingAndSavingUtils::NewBlankMap(false);
    if (!World) return false;
    UStaticMesh* Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
    auto Box = [&](float X, float Length, float Height)
    {
        auto* Actor = World->SpawnActor<AStaticMeshActor>(FVector(X, 0, (Height - 40.f) * .5f), FRotator::ZeroRotator);
        Actor->GetStaticMeshComponent()->SetStaticMesh(Cube);
        Actor->GetStaticMeshComponent()->SetCollisionProfileName(TEXT("BlockAll"));
        Actor->SetActorScale3D(FVector(Length / 100.f, 3.f, (Height + 40.f) / 100.f));
        Actor->SetActorLabel(TEXT("AutoLocomotion_TestFloor"));
    };
    Box(-250, 500, 0);
    for (int32 I = 0; I < 8; ++I) Box(17.5f + I * 35.f, 35.f, (I + 1) * 18.f);
    Box(480, 400, 144);
    World->SpawnActor<ADirectionalLight>(FVector(0,0,500), FRotator(-45,-30,0));
    auto* Bounds = World->SpawnActor<ANavMeshBoundsVolume>(FVector(90,0,100), FRotator::ZeroRotator);
    auto* Builder = NewObject<UCubeBuilder>();
    Builder->X = 1300; Builder->Y = 500; Builder->Z = 500;
    Builder->Build(World, Bounds);
    FNavigationSystem::AddNavigationSystemToWorld(*World, FNavigationSystemRunMode::EditorMode);
    auto* Navigation = FNavigationSystem::GetCurrent<UNavigationSystemV1>(World);
    if (!Navigation) return false;
    Navigation->OnNavigationBoundsUpdated(Bounds);
    Navigation->RemoveNavigationBuildLock(0xff, UNavigationSystemV1::ELockRemovalRebuildAction::NoRebuild);
    Navigation->Build();
    const double Deadline = FPlatformTime::Seconds() + 60;
    while (Navigation->IsNavigationBuildInProgress() && FPlatformTime::Seconds() < Deadline)
    {
        Navigation->Tick(0.033f);
        FTaskGraphInterface::Get().ProcessThreadUntilIdle(ENamedThreads::GameThread);
        FPlatformProcess::Sleep(0.01f);
    }
    FNavLocation Start, End;
    const bool Valid = Navigation->ProjectPointToNavigation(FVector(-250,0,0), Start, FVector(100,100,200)) &&
        Navigation->ProjectPointToNavigation(FVector(550,0,144), End, FVector(100,100,200));
    if (!Valid) { UE_LOG(LogTemp, Error, TEXT("Test map navigation not ready")); return false; }
    const bool Saved = UEditorLoadingAndSavingUtils::SaveMap(World, TEXT("/Game/AutoLocomotion/Tests/StairCourse"));
    UE_LOG(LogTemp, Display, TEXT("AUTO_LOCOMOTION_TEST_MAP %d"), Saved);
    return Saved;
}

bool ExtendGroundTestArea()
{
    UWorld* World = UEditorLoadingAndSavingUtils::LoadMap(TEXT("/Game/AutoLocomotion/Tests/StairCourse"));
    if (!World) return false;
    AStaticMeshActor* Floor = nullptr;
    ANavMeshBoundsVolume* Bounds = nullptr;
    for (TActorIterator<AActor> It(World); It; ++It)
    {
        if (It->GetActorLabel() == TEXT("MultiAction_GroundRunway")) Floor = Cast<AStaticMeshActor>(*It);
        if (!Bounds) Bounds = Cast<ANavMeshBoundsVolume>(*It);
    }
    if (!Floor)
    {
        Floor = World->SpawnActor<AStaticMeshActor>(FVector(-2000,0,-20), FRotator::ZeroRotator);
        Floor->SetActorLabel(TEXT("MultiAction_GroundRunway"));
        Floor->GetStaticMeshComponent()->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube")));
        Floor->GetStaticMeshComponent()->SetCollisionProfileName(TEXT("BlockAll"));
        Floor->SetActorScale3D(FVector(30,7,.4));
    }
    if (!Bounds) return false;
    // Expand the existing valid brush volume; a raw spawned volume has no brush model.
    const FBox OldBounds = Bounds->GetComponentsBoundingBox(true);
    if (!OldBounds.IsValid || OldBounds.GetExtent().GetMin() <= UE_SMALL_NUMBER) return false;
    const FBox NewBounds(FVector(-3500,-450,-150), FVector(750,450,400));
    Bounds->SetActorScale3D(Bounds->GetActorScale3D() * NewBounds.GetExtent() / OldBounds.GetExtent());
    Bounds->SetActorLocation(Bounds->GetActorLocation() + NewBounds.GetCenter() - Bounds->GetComponentsBoundingBox(true).GetCenter());
    Bounds->PostEditMove(true);
    auto* Navigation = FNavigationSystem::GetCurrent<UNavigationSystemV1>(World);
    if (!Navigation) return false;
    World->UpdateWorldComponents(true, false);
    UNavigationSystemV1::UpdateComponentInNavOctree(*Floor->GetStaticMeshComponent());
    Navigation->Tick(.033f);
    Navigation->OnNavigationBoundsUpdated(Bounds);
    Navigation->RemoveNavigationBuildLock(0xff, UNavigationSystemV1::ELockRemovalRebuildAction::NoRebuild);
    Navigation->Build();
    const double Deadline = FPlatformTime::Seconds() + 60;
    while (Navigation->IsNavigationBuildInProgress() && FPlatformTime::Seconds() < Deadline)
    {
        Navigation->Tick(.033f);
        FTaskGraphInterface::Get().ProcessThreadUntilIdle(ENamedThreads::GameThread);
        FPlatformProcess::Sleep(.01f);
    }
    FNavLocation Start, End;
    const bool StartValid = Navigation->ProjectPointToNavigation(FVector(-3300,0,0), Start, FVector(50,50,150));
    const bool EndValid = Navigation->ProjectPointToNavigation(FVector(-650,0,0), End, FVector(50,50,150));
    if (!StartValid || !EndValid)
    {
        UE_LOG(LogTemp, Error, TEXT("GROUND_NAV_FAILED start=%d end=%d floor=%s bounds=%s"), StartValid, EndValid,
            *Floor->GetComponentsBoundingBox().ToString(), *Bounds->GetComponentsBoundingBox(true).ToString());
        return false;
    }
    if (!UEditorLoadingAndSavingUtils::SaveMap(World, TEXT("/Game/AutoLocomotion/Tests/StairCourse"))) return false;
    UE_LOG(LogTemp, Display, TEXT("GROUND_TEST_AREA_OK"));
    return true;
}
template<class T> T* Asset(const TCHAR* Name)
{
    const FString PackageName = EgoLocomotionAssets::PackagePath(Name);
    if (T* Existing = LoadObject<T>(nullptr, *EgoLocomotionAssets::ObjectPath(Name))) return Existing;
    UPackage* Package = CreatePackage(*PackageName);
    T* Result = NewObject<T>(Package, FName(Name), RF_Public | RF_Standalone);
    FAssetRegistryModule::AssetCreated(Result);
    return Result;
}
bool Save(UObject* Object)
{
    Object->MarkPackageDirty();
    FSavePackageArgs Args; Args.TopLevelFlags = RF_Public | RF_Standalone; Args.SaveFlags = SAVE_NoError;
    const FString File = FPackageName::LongPackageNameToFilename(Object->GetOutermost()->GetName(), FPackageName::GetAssetPackageExtension());
    return UPackage::SavePackage(Object->GetOutermost(), Object, *File, Args);
}
template<class T> T* NewNode(UEdGraph* Graph, int32 X, int32 Y)
{
    T* Node = NewObject<T>(Graph);
    Graph->AddNode(Node, false, false);
    Node->CreateNewGuid(); Node->PostPlacedNewNode(); Node->AllocateDefaultPins();
    Node->NodePosX = X; Node->NodePosY = Y;
    return Node;
}

bool InstallGroundClearance(const FString& SpecFile)
{
    FString Text;
    TSharedPtr<FJsonObject> Spec;
    if (!FFileHelper::LoadFileToString(Text, *SpecFile) ||
        !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Spec) || !Spec.IsValid()) return false;
    FString SourcePath, Destination;
    if (!Spec->TryGetStringField(TEXT("source"), SourcePath) ||
        !Spec->TryGetStringField(TEXT("destination"), Destination)) return false;
    auto* Catalog = LoadObject<UEgoLocomotionCatalog>(nullptr, *SourcePath);
    UClass* AnimClass = nullptr;
    UPoseSearchDatabase* Stairs = nullptr;
    FString Error;
    if (!Catalog || !Catalog->ResolveRig(AnimClass, Stairs, Error))
    {
        UE_LOG(LogTemp, Error, TEXT("Could not load terrain catalog %s: %s"), *SourcePath, *Error);
        return false;
    }
    const auto* SourceBP = Cast<UAnimBlueprint>(AnimClass->ClassGeneratedBy);
    auto* Assets = GEditor->GetEditorSubsystem<UEditorAssetSubsystem>();
    const FString BlueprintPath = Destination / TEXT("ABP_Terrain");
    const FString CatalogPath = Destination / TEXT("DA_TerrainCatalog");
    if (!SourceBP || !Assets || FPackageName::DoesPackageExist(BlueprintPath) ||
        FPackageName::DoesPackageExist(CatalogPath)) return false;
    auto* Blueprint = Cast<UAnimBlueprint>(Assets->DuplicateAsset(SourceBP->GetPathName(), BlueprintPath));
    if (!Blueprint) return false;
    UAnimGraphNode_Root* Output = nullptr;
    for (UEdGraph* Graph : Blueprint->FunctionGraphs)
        for (UEdGraphNode* Node : Graph->Nodes)
            if (auto* Root = Cast<UAnimGraphNode_Root>(Node)) Output = Root;
    UEdGraphPin* Result = Output ? Output->FindPin(TEXT("Result"), EGPD_Input) : nullptr;
    if (!Result || Result->LinkedTo.Num() != 1) return false;
    UEdGraphPin* Previous = Result->LinkedTo[0];
    UEdGraph* Graph = Output->GetGraph();
    const int32 X = Output->NodePosX + 200, Y = Output->NodePosY;
    auto* ToCS = NewNode<UAnimGraphNode_LocalToComponentSpace>(Graph, X, Y);
    auto* Clearance = NewNode<UAnimGraphNode_EgoTerrainFeet>(Graph, X + 200, Y);
    auto* ToLocal = NewNode<UAnimGraphNode_ComponentToLocalSpace>(Graph, X + 400, Y);
    Clearance->Node.bGroundClearanceOnly = true;
    Clearance->Node.Pelvis.BoneName = Catalog->StairSkeleton.Pelvis;
    for (int32 Side = 0; Side < 2; ++Side)
    {
        auto& Chain = Side == 0 ? Clearance->Node.Left : Clearance->Node.Right;
        const auto& Leg = Catalog->StairSkeleton.Leg(Side);
        Chain.Proximal.BoneName = Leg.Hip;
        Chain.Bend.BoneName = Leg.Knee;
        Chain.Distal.BoneName = Leg.Ankle;
    }
    Result->BreakAllPinLinks();
    Previous->MakeLinkTo(ToCS->FindPinChecked(TEXT("LocalPose")));
    ToCS->FindPinChecked(TEXT("ComponentPose"))->MakeLinkTo(Clearance->FindPinChecked(TEXT("ComponentPose")));
    Clearance->FindPinChecked(TEXT("Pose"))->MakeLinkTo(ToLocal->FindPinChecked(TEXT("ComponentPose")));
    ToLocal->FindPinChecked(TEXT("Pose"))->MakeLinkTo(Result);
    Output->NodePosX = X + 600;
    FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(Blueprint);
    FCompilerResultsLog Compiler;
    FKismetEditorUtilities::CompileBlueprint(Blueprint, EBlueprintCompileOptions::None, &Compiler);
    if (Compiler.NumErrors || !Blueprint->GeneratedClass || !Save(Blueprint)) return false;
    auto* Copy = Cast<UEgoLocomotionCatalog>(Assets->DuplicateAsset(Catalog->GetPathName(), CatalogPath));
    if (!Copy) return false;
    Copy->AnimationClass = Blueprint->GeneratedClass;
    Copy->StairDatabase = Stairs;
    if (!Save(Copy)) return false;
    UE_LOG(LogTemp, Display, TEXT("GROUND_CLEARANCE_INSTALL_OK %s"), *Copy->GetPathName());
    return true;
}
void AddPelvisRelativeFoot(UPoseSearchSchema* Schema, FName Bone, float Weight = 1.f,
    FName NormalizationGroup = NAME_None, FName Pelvis = TEXT("pelvis"))
{
    // SMPL translation lives on pelvis, below a stationary root. Comparing
    // ankles to that root creates a full-clip translation jump at every loop.
    auto* Position = NewObject<UPoseSearchFeatureChannel_Position>(Schema);
    Position->Bone.BoneName = Bone;
    Position->OriginBone.BoneName = Pelvis;
    Position->Weight = Weight;
    Position->NormalizationGroup = NormalizationGroup;
    Position->InputQueryPose = EInputQueryPose::UseCharacterPose;
    Schema->AddChannel(Position);
    auto* Velocity = NewObject<UPoseSearchFeatureChannel_Velocity>(Schema);
    Velocity->Bone.BoneName = Bone;
    Velocity->OriginBone.BoneName = Pelvis;
    Velocity->bUseCharacterSpaceVelocities = true;
    Velocity->Weight = Weight;
    Velocity->NormalizationGroup = NormalizationGroup;
    Velocity->InputQueryPose = EInputQueryPose::UseCharacterPose;
    Schema->AddChannel(Velocity);
}

#include "EgoRequestedActionSetup.inl"
#include "EgoObstacleJumpSetup.inl"
#include "EgoVaultSetup.inl"
#include "EgoDropSetup.inl"
#include "EgoConfiguredTerrainSetup.inl"

bool RepairPoseOrigin()
{
    auto* Schema = LoadObject<UPoseSearchSchema>(nullptr, TEXT("/Game/AutoLocomotion/PSS_SMPL.PSS_SMPL"));
    if (!Schema) return false;
    FArrayProperty* Property = FindFProperty<FArrayProperty>(Schema->GetClass(), TEXT("Channels"));
    if (!Property) return false;
    auto& Channels = *Property->ContainerPtrToValuePtr<TArray<TObjectPtr<UPoseSearchFeatureChannel>>>(Schema);
    TArray<FPoseSearchBone> Feet;
    for (int32 I = Channels.Num()-1; I >= 0; --I)
    {
        auto* Pose = Cast<UPoseSearchFeatureChannel_Pose>(Channels[I]);
        if (!Pose || Pose->SampledBones.Num() != 2) continue;
        if (!Pose->SampledBones.ContainsByPredicate([](const FPoseSearchBone& B) { return B.Reference.BoneName == TEXT("left_ankle"); }) ||
            !Pose->SampledBones.ContainsByPredicate([](const FPoseSearchBone& B) { return B.Reference.BoneName == TEXT("right_ankle"); })) continue;
        for (auto Bone : Pose->SampledBones) { Bone.Weight *= Pose->Weight; Feet.Add(Bone); }
        Channels.RemoveAt(I);
    }
    for (const auto& Bone : Feet) AddPelvisRelativeFoot(Schema, Bone.Reference.BoneName, Bone.Weight, Bone.NormalizationGroup);
    Schema->PostEditChange();
    if (!Save(Schema)) return false;
    using namespace UE::PoseSearch;
    for (const TCHAR* Name : {TEXT("PSD_Walk"), TEXT("PSD_Stair")})
    {
        const FString Path = FString::Printf(TEXT("/Game/AutoLocomotion/%s.%s"), Name, Name);
        auto* Database = LoadObject<UPoseSearchDatabase>(nullptr, *Path);
        if (!Database || FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(Database,
            ERequestAsyncBuildFlag::NewRequest | ERequestAsyncBuildFlag::WaitForCompletion) != EAsyncBuildIndexResult::Success)
            return false;
        if (!Save(Database)) return false;
        UE_LOG(LogTemp, Display, TEXT("PELVIS_ORIGIN_INDEX_OK %s"), Name);
    }
    UE_LOG(LogTemp, Display, TEXT("PELVIS_ORIGIN_REPAIR_OK replaced=%d"), Feet.Num());
    return true;
}

bool InstallGroundActions(const FString& Params)
{
    using namespace EgoLocomotionAssets;
    auto* Walk = LoadObject<UPoseSearchDatabase>(nullptr, *ObjectPath(WalkDatabaseName));
    FString RunPath = TEXT("/Game/AutoLocomotion/Clips/run_forward.run_forward");
    FParse::Value(*Params, TEXT("RunAnimation="), RunPath);
    auto* Clip = LoadObject<UAnimSequence>(nullptr, *RunPath);
    if (!Walk || !Walk->Schema || !Clip || Walk->Schema->GetRoledSkeletons().IsEmpty() ||
        Clip->GetSkeleton() != Walk->Schema->GetRoledSkeletons()[0].Skeleton)
    { UE_LOG(LogTemp, Error, TEXT("Ground action setup requires compatible walk and run assets")); return false; }
    auto* Run = Asset<UPoseSearchDatabase>(TEXT("PSD_Run"));
    if (Run->GetNumAnimationAssets() == 0)
    {
        Clip->bLoop = true;
        if (!Save(Clip)) return false;
        Run->Schema = Walk->Schema;
        Run->PoseSearchMode = EPoseSearchMode::BruteForce;
        FPoseSearchDatabaseAnimationAsset Entry; Entry.AnimAsset = Clip;
        Run->AddAnimationAsset(Entry);
    }
    using namespace UE::PoseSearch;
    if (FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(Run,
        ERequestAsyncBuildFlag::NewRequest | ERequestAsyncBuildFlag::WaitForCompletion) != EAsyncBuildIndexResult::Success || !Save(Run)) return false;
    auto* Catalog = Asset<UEgoLocomotionCatalog>(CatalogName);
    if (Catalog->AnimationClass.IsNull())
        Catalog->AnimationClass = TSoftClassPtr<UAnimInstance>(FSoftObjectPath(ObjectPath(BlueprintName) + TEXT("_C")));
    if (Catalog->StairDatabase.IsNull())
        Catalog->StairDatabase = TSoftObjectPtr<UPoseSearchDatabase>(FSoftObjectPath(ObjectPath(StairDatabaseName)));
    if (Catalog->GroundActions.IsEmpty())
    {
        FEgoGroundAction WalkAction; WalkAction.Name = TEXT("Walk"); WalkAction.Database = Walk; WalkAction.ReferenceSpeed = 120.f;
        FEgoGroundAction RunAction; RunAction.Name = TEXT("Run"); RunAction.Database = Run; RunAction.ReferenceSpeed = 400.f;
        RunAction.MinimumSpeed = 220.f;
        FParse::Value(*Params, TEXT("RunSpeed="), RunAction.ReferenceSpeed);
        Catalog->GroundActions = {WalkAction, RunAction};
    }
    if (FParse::Param(*Params, TEXT("CalibrateStride")))
    {
        for (auto& Action : Catalog->GroundActions)
        {
            if (Action.Database == Run && Action.MinimumSpeed == 0.f) Action.MinimumSpeed = 220.f;
            UAnimSequence* Animation = nullptr;
            if (Action.Database) for (int32 I=0; I<Action.Database->GetNumAnimationAssets(); ++I)
            {
                UObject* Entry = Action.Database->GetAnimationAsset(I);
                if (!Entry) continue; // Editor databases can contain empty rows.
                if (Animation || !Cast<UAnimSequence>(Entry))
                { UE_LOG(LogTemp, Error, TEXT("Stride calibration requires one valid sequence per action: %s"), *Action.Name.ToString()); return false; }
                Animation = Cast<UAnimSequence>(Entry);
            }
            if (!Animation || Animation->GetPlayLength() <= 0.f)
            { UE_LOG(LogTemp, Error, TEXT("No valid sequence to calibrate: %s"), *Action.Name.ToString()); return false; }
            const auto& Ref = Animation->GetSkeleton()->GetReferenceSkeleton();
            const int32 Root = Ref.FindBoneIndex(TEXT("pelvis"));
            if (Root == INDEX_NONE) return false;
            auto Position = [&](double Time)
            {
                FTransform Pose = FTransform::Identity;
                for (int32 Bone = Root; Bone != INDEX_NONE; Bone = Ref.GetParentIndex(Bone))
                {
                    FTransform Local;
                    Animation->GetBoneTransform(Local, FSkeletonPoseBoneIndex(Bone), FAnimExtractContext(Time, false), true);
                    Pose *= Local;
                }
                return Pose.GetLocation();
            };
            const float AuthoredSpeed = FVector::Dist2D(Position(0.), Position(Animation->GetPlayLength())) / Animation->GetPlayLength();
            if (AuthoredSpeed < 1.f) return false; // In-place imports require an explicit calibrated speed.
            Action.ReferenceSpeed = AuthoredSpeed;
            Action.MinPlayRate = .1f;
            Action.MaxPlayRate = 2.f;
            UE_LOG(LogTemp, Display, TEXT("STRIDE_CALIBRATED %s reference=%.3f boundary=%.1f"),
                *Action.Name.ToString(), Action.ReferenceSpeed, Action.MinimumSpeed);
        }
    }
    FString Error;
    if (!Catalog->Validate(Error)) { UE_LOG(LogTemp, Error, TEXT("%s"), *Error); return false; }
    if (!Save(Catalog)) return false;
    UE_LOG(LogTemp, Display, TEXT("GROUND_ACTIONS_INSTALL_OK %d actions"), Catalog->GroundActions.Num());
    return true;
}

bool InstallTurnActions()
{
    auto* Catalog = UEgoLocomotionCatalog::LoadDefault();
    if (!Catalog || Catalog->GroundActions.IsEmpty()) return false;
    const auto* Schema = Catalog->GroundActions[0].Database->Schema.Get();
    const TCHAR* Clips[] = {TEXT("turn_left_90"),TEXT("turn_right_90"),TEXT("turn_left_180"),TEXT("turn_right_180")};
    const float Angles[] = {-90.f,90.f,-180.f,180.f};
    TArray<FEgoTurnAction> Turns;
    for (int32 ClipIndex=0; ClipIndex<4; ++ClipIndex)
    {
        const FString Name = Clips[ClipIndex];
        auto* Source = LoadObject<UAnimSequence>(nullptr, *FString::Printf(TEXT("/Game/AutoLocomotion/Clips/%s.%s"), *Name, *Name));
        if (!Source || Source->GetSkeleton()!=Schema->GetRoledSkeletons()[0].Skeleton) return false;
        const FReferenceSkeleton& Ref = Source->GetSkeleton()->GetReferenceSkeleton();
        const int32 PelvisIndex = Ref.FindBoneIndex(TEXT("pelvis"));
        const int32 LeftShoulder = Ref.FindBoneIndex(TEXT("left_shoulder"));
        const int32 RightShoulder = Ref.FindBoneIndex(TEXT("right_shoulder"));
        if (PelvisIndex == INDEX_NONE || LeftShoulder == INDEX_NONE || RightShoulder == INDEX_NONE) return false;
        auto ComponentPose = [&](int32 Bone, double Time)
        {
            FTransform Pose = FTransform::Identity;
            for (; Bone != INDEX_NONE; Bone = Ref.GetParentIndex(Bone))
            {
                FTransform Local;
                Source->GetBoneTransform(Local, FSkeletonPoseBoneIndex(Bone), FAnimExtractContext(Time, false), true);
                Pose *= Local;
            }
            return Pose;
        };
        const int32 Count = Source->GetDataModel()->GetNumberOfKeys();
        if (Count < 2) return false;
        TArray<FVector3f> Positions, Scales;
        TArray<FQuat4f> Rotations;
        TArray<float> Yaws;
        const FVector InitialPelvis = ComponentPose(PelvisIndex, 0.).GetLocation();
        const FVector Pivot(InitialPelvis.X, InitialPelvis.Y, 0.);
        float PreviousYaw = 0, UnwrappedYaw = 0;
        for (int32 I=0; I<Count; ++I)
        {
            const double Time = Source->GetPlayLength() * I / (Count-1.);
            FTransform Local;
            Source->GetBoneTransform(Local, FSkeletonPoseBoneIndex(PelvisIndex), FAnimExtractContext(Time, false), true);
            const FTransform Parent = ComponentPose(Ref.GetParentIndex(PelvisIndex), Time);
            const FTransform Pelvis = Local * Parent;
            // The authored pelvis can lag the torso by ~80 degrees during a half-turn.
            // Extract whole-body facing from the shoulder line, not pelvis rotation;
            // otherwise the remaining torso turn is added to the actor's world turn.
            const FVector ShoulderAxis = ComponentPose(RightShoulder, Time).GetLocation() -
                ComponentPose(LeftShoulder, Time).GetLocation();
            if (ShoulderAxis.SizeSquared2D() < UE_SMALL_NUMBER) return false;
            const float RawYaw = ShoulderAxis.Rotation().Yaw;
            if (I == 0) PreviousYaw = RawYaw;
            UnwrappedYaw += FMath::FindDeltaAngleDegrees(PreviousYaw, RawYaw);
            PreviousYaw = RawYaw;
            Yaws.Add(UnwrappedYaw);
            // A rigid correction at the pelvis keeps all authored joint poses intact.
            // The runtime actor reapplies this heading using the requested path angle.
            const FQuat Correction(FVector::UpVector, FMath::DegreesToRadians(-UnwrappedYaw));
            const FQuat NeutralLocal = (Parent.GetRotation().Inverse() * Correction * Pelvis.GetRotation()).GetNormalized();
            const FVector Centered = Correction.RotateVector(Pelvis.GetLocation() - Pivot);
            Positions.Add(FVector3f(Parent.InverseTransformPosition(Centered)));
            Rotations.Add(FQuat4f(NeutralLocal));
            Scales.Add(FVector3f(Local.GetScale3D()));
        }
        if (Yaws.Last()*Angles[ClipIndex]<=0 || FMath::Abs(Yaws.Last())<20.f) return false;
        const FString AdaptedName = Name + TEXT("_InPlace");
        const FString PackageName = TEXT("/Game/AutoLocomotion/Adapted/") + AdaptedName;
        auto* Clip = LoadObject<UAnimSequence>(nullptr, *(PackageName+TEXT(".")+AdaptedName));
        if (!Clip)
        {
            Clip = CastChecked<UAnimSequence>(StaticDuplicateObject(Source, CreatePackage(*PackageName), FName(*AdaptedName)));
            FAssetRegistryModule::AssetCreated(Clip);
        }
        auto& Controller = Clip->GetController();
        Controller.OpenBracket(FText::FromString(TEXT("Normalize turn heading")), false);
        const bool KeysSet = Controller.SetBoneTrackKeys(TEXT("pelvis"), Positions, Rotations, Scales, false);
        Controller.CloseBracket(false);
        if (!KeysSet) return false;
        Clip->bLoop = false;
        Clip->PostEditChange();
        if (!Save(Clip)) return false;
        auto* Database = Asset<UPoseSearchDatabase>(*(TEXT("PSD_")+Name));
        Database->Schema = Schema;
        Database->PoseSearchMode = EPoseSearchMode::BruteForce;
        Database->ExcludeFromDatabaseParameters = FFloatInterval(0.f, 0.f);
        for (int32 I=Database->GetNumAnimationAssets()-1; I>=0; --I) Database->RemoveAnimationAssetAt(I);
        FPoseSearchDatabaseAnimationAsset Entry; Entry.AnimAsset = Clip;
        Database->AddAnimationAsset(Entry);
        using namespace UE::PoseSearch;
        if (FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(Database,
            ERequestAsyncBuildFlag::NewRequest | ERequestAsyncBuildFlag::WaitForCompletion) != EAsyncBuildIndexResult::Success || !Save(Database)) return false;
        FEgoTurnAction Turn;
        Turn.Name = FName(*Name); Turn.Database = Database; Turn.Animation = Clip;
        Turn.NominalYaw = Angles[ClipIndex]; Turn.MeasuredYaw = Yaws.Last();
        float Progress = 0;
        for (float Yaw : Yaws) { Progress = FMath::Max(Progress, FMath::Clamp(Yaw / Yaws.Last(), 0.f, 1.f)); Turn.Progress.Add(Progress); }
        Turns.Add(Turn);
        UE_LOG(LogTemp, Display, TEXT("TURN_ADAPTED %s sourceYaw=%.2f nominalYaw=%.2f keys=%d"), *Name, Turn.MeasuredYaw, Turn.NominalYaw, Count);
    }
    Catalog->TurnActions = Turns;
    FString Error;
    if (!Catalog->Validate(Error) || !Save(Catalog)) return false;
    UE_LOG(LogTemp, Display, TEXT("TURN_ACTIONS_INSTALL_OK"));
    return true;
}

bool Install(UAnimBlueprint* Original, const FString& Params)
{
    auto* Schema = Asset<UPoseSearchSchema>(TEXT("PSS_SMPL"));
    if (Schema->GetRoledSkeletons().IsEmpty())
    {
        Schema->AddSkeleton(Original->TargetSkeleton);
        for (FName Name : {FName(TEXT("left_ankle")), FName(TEXT("right_ankle"))})
            AddPelvisRelativeFoot(Schema, Name);
        auto* Trajectory = NewObject<UPoseSearchFeatureChannel_Trajectory>(Schema);
        Trajectory->Samples.Reset();
        for (float Time : {0.f, 0.3f, 0.6f})
        {
            FPoseSearchTrajectorySample Sample; Sample.Offset = Time;
            Sample.Flags = int32(EPoseSearchTrajectoryFlags::PositionXY | EPoseSearchTrajectoryFlags::FacingDirectionXY);
            Trajectory->Samples.Add(Sample);
        }
        Schema->AddChannel(Trajectory);
        Schema->PostEditChange();
    }
    UPoseSearchDatabase* Databases[2];
    const TCHAR* Names[2] = {EgoLocomotionAssets::WalkDatabaseName, EgoLocomotionAssets::StairDatabaseName};
    FString Sequences[2] = {TEXT("/Game/AutoLocomotion/Clips/walk_forward.walk_forward"),
        TEXT("/Game/SMPL_ACTIONS/StairFootPlant/StairUp_Nav_v06.StairUp_Nav_v06")};
    const bool OverrideSequence[2] = {
        FParse::Value(*Params, TEXT("WalkAnimation="), Sequences[0]),
        FParse::Value(*Params, TEXT("StairAnimation="), Sequences[1])};
    for (int32 I = 0; I < 2; ++I)
    {
        Databases[I] = Asset<UPoseSearchDatabase>(Names[I]);
        Databases[I]->Schema = Schema;
        Databases[I]->PoseSearchMode = EPoseSearchMode::BruteForce;
        // Asset databases are the configuration source. Re-running setup must
        // preserve user-selected clips rather than silently replacing entry 0.
        for (int32 EntryIndex = Databases[I]->GetNumAnimationAssets() - 1; EntryIndex >= 0; --EntryIndex)
            if (!Databases[I]->GetAnimationAsset(EntryIndex)) Databases[I]->RemoveAnimationAssetAt(EntryIndex);
        if (Databases[I]->GetNumAnimationAssets() == 0 || OverrideSequence[I])
        {
            UAnimSequence* OriginalSequence = LoadObject<UAnimSequence>(nullptr, *Sequences[I]);
            if (!OriginalSequence)
            { UE_LOG(LogTemp, Error, TEXT("Missing animation for %s: %s"), Names[I], *Sequences[I]); return false; }
            // Keep loop settings on dedicated auto clips, not shared source assets.
            FString ClipPackage = TEXT("/Game/AutoLocomotion/Clips/") + OriginalSequence->GetName();
            UAnimSequence* Clip = OriginalSequence;
            if (OriginalSequence->GetOutermost()->GetName() != ClipPackage)
            {
                Clip = LoadObject<UAnimSequence>(nullptr, *(ClipPackage + TEXT(".") + OriginalSequence->GetName()));
                if (!Clip)
                {
                    Clip = CastChecked<UAnimSequence>(StaticDuplicateObject(OriginalSequence, CreatePackage(*ClipPackage), OriginalSequence->GetFName()));
                    FAssetRegistryModule::AssetCreated(Clip);
                }
                else if (OverrideSequence[I])
                {
                    // Do not substitute a same-named copy for an explicit selection.
                    UE_LOG(LogTemp, Error, TEXT("%s already exists; pass that auto clip explicitly or use a uniquely named clip"), *ClipPackage);
                    return false;
                }
            }
            Clip->bLoop = true;
            if (!Save(Clip)) return false;
            FPoseSearchDatabaseAnimationAsset Entry; Entry.AnimAsset = Clip;
            if (Databases[I]->GetNumAnimationAssets() == 0) Databases[I]->AddAnimationAsset(Entry);
            else Databases[I]->SetAnimationAssetAt(Entry, 0);
        }
        using namespace UE::PoseSearch;
        if (FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(Databases[I],
            ERequestAsyncBuildFlag::NewRequest | ERequestAsyncBuildFlag::WaitForCompletion) != EAsyncBuildIndexResult::Success)
        { UE_LOG(LogTemp, Error, TEXT("Pose Search indexing failed: %s"), Names[I]); return false; }
    }
    const TCHAR* BlueprintName = EgoLocomotionAssets::BlueprintName;
    UAnimBlueprint* BP = LoadObject<UAnimBlueprint>(nullptr, *EgoLocomotionAssets::ObjectPath(BlueprintName));
    if (!BP)
    {
        BP = CastChecked<UAnimBlueprint>(StaticDuplicateObject(Original,
            CreatePackage(*EgoLocomotionAssets::PackagePath(BlueprintName)), BlueprintName));
        FAssetRegistryModule::AssetCreated(BP);
        TArray<UEdGraph*> Graphs; BP->GetAllGraphs(Graphs);
        UAnimGraphNode_Slot* Slot = nullptr;
        for (UEdGraph* Graph : Graphs) for (UEdGraphNode* Node : Graph->Nodes)
            if (auto* Found = Cast<UAnimGraphNode_Slot>(Node)) Slot = Found;
        if (!Slot) return false;
        UEdGraph* Graph = Slot->GetGraph();
        auto* Matching = NewNode<UAnimGraphNode_MotionMatching>(Graph, Slot->NodePosX - 600, Slot->NodePosY);
        FStructProperty* MMProperty = FindFProperty<FStructProperty>(Matching->GetClass(), TEXT("Node"));
        void* MM = MMProperty->ContainerPtrToValuePtr<void>(Matching);
        FindFProperty<FObjectPropertyBase>(MMProperty->Struct, TEXT("Database"))->SetObjectPropertyValue_InContainer(MM, Databases[0]);
        FindFProperty<FFloatProperty>(MMProperty->Struct, TEXT("BlendTime"))->SetPropertyValue_InContainer(MM, 0.15f);
        Matching->ReconstructNode();
        auto* History = NewNode<UAnimGraphNode_PoseSearchHistoryCollector>(Graph, Slot->NodePosX - 300, Slot->NodePosY);
        FStructProperty* HistoryProperty = FindFProperty<FStructProperty>(History->GetClass(), TEXT("Node"));
        auto* HistoryNode = HistoryProperty->ContainerPtrToValuePtr<FAnimNode_PoseSearchHistoryCollector>(History);
        HistoryNode->bGenerateTrajectory = false;
        HistoryNode->PoseCount = 8;
        for (FName Name : {FName(TEXT("left_ankle")), FName(TEXT("right_ankle")), FName(TEXT("pelvis"))})
        { FBoneReference Bone; Bone.BoneName = Name; HistoryNode->CollectedBones.Add(Bone); }
        UEdGraphPin* Input = Slot->FindPin(TEXT("Source"));
        Input->BreakAllPinLinks();
        Matching->FindPin(TEXT("Pose"))->MakeLinkTo(History->FindPin(TEXT("Source")));
        History->FindPin(TEXT("Pose"))->MakeLinkTo(Input);
    }
    FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(BP);
    FCompilerResultsLog Results;
    FKismetEditorUtilities::CompileBlueprint(BP, EBlueprintCompileOptions::None, &Results);
    if (Results.NumErrors) return false;
    if (!Save(Schema) || !Save(Databases[0]) || !Save(Databases[1]) || !Save(BP)) return false;
    UE_LOG(LogTemp, Display, TEXT("AUTO_LOCOMOTION_INSTALL_OK %s"), *BP->GetPathName());
    return true;
}
}

IMPLEMENT_MODULE(FDefaultModuleImpl, EgoLocomotionEditor)

UEgoLocomotionSetupCommandlet::UEgoLocomotionSetupCommandlet()
{
    IsClient = false; IsServer = false; IsEditor = true; LogToConsole = true;
}

int32 UEgoLocomotionSetupCommandlet::Main(const FString& Params)
{
    FString ClearanceSpec;
    if (FParse::Value(*Params, TEXT("GroundClearanceSpec="), ClearanceSpec))
        return InstallGroundClearance(ClearanceSpec) ? 0 : 14;
    FString VaultSource;
    if (FParse::Value(*Params, TEXT("ExportVaultSource="), VaultSource))
        return ExportVaultSource(VaultSource) ? 0 : 13;
    FString TerrainSpec;
    if (FParse::Value(*Params, TEXT("TerrainCatalogSpec="), TerrainSpec))
        return InstallConfiguredTerrain(TerrainSpec) ? 0 : 12;
    if (FParse::Param(*Params, TEXT("InstallDropRail"))) return InstallDropRail() ? 0 : 11;
    if (FParse::Param(*Params, TEXT("InstallVaultBox"))) return InstallVaultTwoHand(true) ? 0 : 10;
    if (FParse::Param(*Params, TEXT("InstallVaultTwoHand"))) return InstallVaultTwoHand() ? 0 : 10;
    if (FParse::Param(*Params, TEXT("InstallRequestedActions"))) return InstallRequestedActions() ? 0 : 9;
    if (FParse::Param(*Params, TEXT("InstallTurnActions"))) return InstallTurnActions() ? 0 : 8;
    if (FParse::Param(*Params, TEXT("ExtendGroundTestArea"))) return ExtendGroundTestArea() ? 0 : 7;
    if (FParse::Param(*Params, TEXT("InstallGroundActions"))) return InstallGroundActions(Params) ? 0 : 6;
    if (FParse::Param(*Params, TEXT("RepairPoseOrigin"))) return RepairPoseOrigin() ? 0 : 5;
    if (FParse::Param(*Params, TEXT("GeometryTests")))
    {
        FModuleManager::Get().LoadModuleChecked(TEXT("MoveAnyX"));
        auto& Framework = FAutomationTestFramework::Get();
        Framework.SetRequestedTestFilter(EAutomationTestFlags::EngineFilter);
        for (const TCHAR* Name : {TEXT("FEgoTerrainProfilesTest"), TEXT("FEgoStairSurfaceTest"),
            TEXT("FEgoStairPelvisTest"), TEXT("FEgoStairPhaseTest"), TEXT("FEgoMotionTransitionTest")})
        {
            Framework.StartTestByName(Name, 0);
            if (!GIsAutomationTesting) { UE_LOG(LogTemp, Error, TEXT("AUTO_TEST_NOT_STARTED %s"), Name); return 4; }
            FAutomationTestExecutionInfo Info;
            if (!Framework.StopTest(Info)) { UE_LOG(LogTemp, Error, TEXT("AUTO_TEST_FAILED %s"), Name); return 4; }
            UE_LOG(LogTemp, Display, TEXT("AUTO_TEST_PASSED %s"), Name);
        }
    }
    UAnimBlueprint* BP = LoadObject<UAnimBlueprint>(nullptr, TEXT("/Game/SMPL_UTILS/SMPL_walk_ABP.SMPL_walk_ABP"));
    if (!BP) return 1;
    FString Report = FString::Printf(TEXT("Blueprint %s Skeleton %s Parent %s\n"), *BP->GetPathName(), *GetPathNameSafe(BP->TargetSkeleton), *GetPathNameSafe(BP->ParentClass));
    TArray<UEdGraph*> Graphs;
    BP->GetAllGraphs(Graphs);
    for (UEdGraph* Graph : Graphs)
    {
        Report += FString::Printf(TEXT("\nGRAPH %s\n"), *Graph->GetPathName());
        for (UEdGraphNode* Node : Graph->Nodes)
        {
            Report += FString::Printf(TEXT("NODE %s %s %s\n"), *Node->GetName(), *Node->GetClass()->GetName(), *Node->GetNodeTitle(ENodeTitleType::FullTitle).ToString());
            for (UEdGraphPin* Pin : Node->Pins)
            {
                Report += FString::Printf(TEXT("  %s %s = %s"), Pin->Direction == EGPD_Input ? TEXT("IN") : TEXT("OUT"), *Pin->PinName.ToString(), *Pin->DefaultValue);
                for (UEdGraphPin* Link : Pin->LinkedTo) Report += FString::Printf(TEXT(" -> %s.%s"), *Link->GetOwningNode()->GetName(), *Link->PinName.ToString());
                Report += TEXT("\n");
            }
            if (FStructProperty* Prop = FindFProperty<FStructProperty>(Node->GetClass(), TEXT("Node")))
            {
                FString Value;
                Prop->ExportText_InContainer(0, Value, Node, nullptr, Node, PPF_None);
                Report += Value + TEXT("\n");
            }
        }
    }
    const FString Filename = FPaths::ProjectSavedDir() / TEXT("AutoLocomotion/AnimGraphBefore.txt");
    IFileManager::Get().MakeDirectory(*FPaths::GetPath(Filename), true);
    FFileHelper::SaveStringToFile(Report, *Filename);
    UE_LOG(LogTemp, Display, TEXT("AUTO_LOCOMOTION_INSPECT %s"), *Filename);
    if (FParse::Param(*Params, TEXT("Install")) && !Install(BP, Params)) return 2;
    if (FParse::Param(*Params, TEXT("TestMap")) && !CreateTestMap()) return 3;
    return 0;
}

bool UEgoLocomotionSetupCommandlet::InstallJumpForwardAssets()
{
    if (!GEditor || GEditor->PlayWorld) return false;
    return InstallObstacleJump();
}

bool UEgoLocomotionSetupCommandlet::InstallVaultTwoHandAssets()
{
    if (!GEditor || GEditor->PlayWorld) return false;
    return InstallVaultTwoHand();
}
