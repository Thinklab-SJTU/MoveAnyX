#if WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"
#include "HumanoidLocomotionLibrary.h"
#include "EgoLocomotionCatalog.h"
#include "PoseSearch/PoseSearchDerivedData.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/SkeletalMesh.h"
#include "EngineUtils.h"
#include "AIController.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "Components/CapsuleComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Navigation/PathFollowingComponent.h"
#include "NavigationSystem.h"
#include "NavigationData.h"
#include "NavMesh/RecastNavMesh.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/BufferArchive.h"
#include "Misc/CommandLine.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoVaultBoxContactTest,"Ego.Traversal.VaultBoxContacts",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FEgoVaultBoxContactTest::RunTest(const FString&)
{
    UWorld* World=nullptr;
    for(const auto& Context:GEngine->GetWorldContexts())
        if(Context.WorldType==EWorldType::Editor && Context.World() && Context.World()->GetMapName().Contains(TEXT("StairCourse")))World=Context.World();
    if(!TestNotNull(TEXT("Existing temporary arena loaded"),World))return false;
    auto* Catalog=UEgoLocomotionCatalog::LoadDefault();
    if(!TestTrue(TEXT("Independent vault_box selected"),Catalog && Catalog->VaultProfile && Catalog->ActiveVault().Name==TEXT("vault_box")))return false;
    const bool Extended=FParse::Param(FCommandLine::Get(),TEXT("VaultAdaptationExtended"));
    const auto OriginalAction=Catalog->VaultProfile->Action;
    if(FParse::Param(FCommandLine::Get(),TEXT("VaultProbeLower")))Catalog->VaultProfile->Action.MaxLowerHeightAdjustment=45.f;
    auto* TwoHand=LoadObject<UEgoVaultProfile>(nullptr,TEXT("/Game/AutoLocomotion/DA_vault_two_hand.DA_vault_two_hand"));
    TestTrue(TEXT("Two-hand capability remains separately available"),TwoHand && TwoHand->Action.IsValid());
    using namespace UE::PoseSearch;
    if(!TestTrue(TEXT("Vault index ready"),FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(Catalog->ActiveVault().Database,ERequestAsyncBuildFlag::NewRequest|ERequestAsyncBuildFlag::WaitForCompletion)==EAsyncBuildIndexResult::Success))return false;
    AStaticMeshActor* Obstacle=nullptr;
    for(TActorIterator<AStaticMeshActor> It(World);It;++It)
        if(It->GetActorLabel()==TEXT("VaultCalibration_H80_D40")){Obstacle=*It;break;}
    if(!TestNotNull(TEXT("Existing calibration obstacle"),Obstacle))return false;
    const FTransform Original=Obstacle->GetActorTransform();
    auto* Nav=FNavigationSystem::GetCurrent<UNavigationSystemV1>(World);
    auto* Recast=Nav?Cast<ARecastNavMesh>(Nav->GetDefaultNavDataInstance(FNavigationSystem::DontCreate)):nullptr;
    if(!TestNotNull(TEXT("Arena navigation"),Recast))return false;
    UClass* Class=LoadClass<ACharacter>(nullptr,TEXT("/Game/SMPLCharacter.SMPLCharacter_C"));
    FActorSpawnParameters Spawn;Spawn.ObjectFlags|=RF_Transient;Spawn.SpawnCollisionHandlingOverride=ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
    auto* C=World->SpawnActor<ACharacter>(Class,FVector(-2000,100,90.15),FRotator::ZeroRotator,Spawn);
    auto* AI=World->SpawnActor<AAIController>();AI->Possess(C);auto* F=AI->GetPathFollowingComponent();F->UpdateCachedComponents();
    auto* Mesh=C->GetMesh();auto* M=C->GetCharacterMovement();Mesh->InitAnim(true);
    Mesh->VisibilityBasedAnimTickOption=EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
    auto* L=C->FindComponentByClass<UHumanoidLocomotionComponent>();
    if(!L){L=NewObject<UHumanoidLocomotionComponent>(C);C->AddInstanceComponent(L);L->RegisterComponent();}
    FString Error;if(!TestTrue(TEXT("Locomotion initialized"),L->Enable(120,false,Error))){C->Destroy();AI->Destroy();return false;}
    FString CSV=TEXT("height,yaw,rate,phase,left_weight,right_weight,left_error,right_error,skin_clearance\n");
    const auto& A=Catalog->ActiveVault();
    const TArray<float> Heights=Extended?TArray<float>{55,60,65,75,80}:TArray<float>{65,70,75,80};
    const TArray<float> Depths=Extended?TArray<float>{40,80}:TArray<float>{40};
    const TArray<float> Angles=Extended?TArray<float>{-50,-35,-20,0,20,35,50}:TArray<float>{0,20};
    int32 Executed=0,Rejected=0;
    for(float Height:Heights)for(float Depth:Depths)
    {
        Obstacle->SetActorScale3D(FVector(Depth/100.f,2.4,Height/100.f));Obstacle->SetActorLocation(FVector(-1600,100,Height*.5f));
        Nav->Build();Recast->EnsureBuildCompletion();
        for(float Yaw:Angles)for(int32 Rate=0;Rate<2;++Rate)
        {
            const FVector Direction=FRotator(0,Yaw,0).Vector();
            FString Why,Detailed;bool Accepted=false;
            for(float Distance=300.f;Distance>=110.f && !Accepted;Distance-=4.f)
            {
                C->SetActorLocation(FVector(-1600,100,90.15)-Direction*Distance);C->SetActorRotation(FRotator(0,Yaw,0));
                M->SetMovementMode(MOVE_Walking);M->Velocity=Direction*120;
                FHitResult Floor;FCollisionQueryParams Q(SCENE_QUERY_STAT(VaultBoxContactFloor),false,C);
                World->LineTraceSingleByChannel(Floor,C->GetActorLocation(),C->GetActorLocation()-FVector(0,0,150),ECC_Visibility,Q);
                M->CurrentFloor.HitResult=Floor;M->CurrentFloor.bBlockingHit=M->CurrentFloor.bWalkableFloor=true;
                const auto Assessment=L->InspectObstacleVault(Direction);Why=Assessment.Reason;if(!Why.Contains(TEXT("entry distance")))Detailed=Why;
                Accepted=Assessment.CanVault;
            }
            if(!Accepted && !Detailed.IsEmpty())Why=Detailed;
            if(!Accepted && Extended && (Height<65 || Depth!=40 || (Yaw!=0 && Yaw!=20)))
            {++Rejected;AddInfo(FString::Printf(TEXT("ADAPTATION_SAFE_REJECTION height=%.0f depth=%.0f yaw=%.0f: %s"),Height,Depth,Yaw,*Why));continue;}
            if(!TestTrue(FString::Printf(TEXT("Box %.0f cm depth %.0f yaw %.0f rate %d has a safe entry: %s"),Height,Depth,Yaw,Rate,*Why),Accepted))continue;
            ++Executed;
            // Executor/contact coverage uses a real paused request. The manual
            // end-to-end test separately exercises a route produced by NavMesh.
            const FVector Goal=FVector(-1600,100,2)+Direction*500;
            const auto Path=MakeShared<FNavigationPath,ESPMode::ThreadSafe>(TArray<FVector>{C->GetActorLocation()-FVector(0,0,88),Goal});
            FAIMoveRequest Move;Move.SetGoalLocation(Goal);Move.SetAcceptanceRadius(12);Move.SetUsePathfinding(false);
            const auto ID=AI->RequestMove(Move,Path);
            if(!TestTrue(TEXT("Accepted vault starts"),L->RequestObstacleVault(Direction,Why))){AI->StopMovement();continue;}
            const FVector Landing=L->VaultAssessment.Landing;
            int32 Contacts[2]={0,0};float PalmError[2]={0,0},ArmChange[2]={0,0},ArmLength[2]={0,0};
            float MaxPalmGap[2]={0,0},NormalError[2]={0,0};
            float PalmSideZ[2]={-1.f,-1.f};
            float MinSkin=MAX_flt,MinFingers=MAX_flt;bool Reversed=false;FVector MinPoint=FVector::ZeroVector;FName NearBone;float BadPhase=0;
            for(int32 Frame=0;Frame<600 && L->VaultActive;++Frame)
            {
                const float Dt=Rate?(Frame%2?.011f:.027f):1.f/60;
                L->UpdateVault(Dt);
                // The normal world callback updates locomotion-0 IK weights.
                // Skipping it leaves the walking pelvis offset active in flight.
                FWorldDelegates::OnWorldPostActorTick.Broadcast(World,LEVELTICK_All,Dt);
                ++GFrameCounter;Mesh->TickAnimation(Dt,false);Mesh->RefreshBoneTransforms();Mesh->HandleExistingParallelEvaluationTask(true,true);
                if(L->VaultReversing){Reversed=true;break;}
                float Errors[2]={0,0};FVector Palms[2];bool HasPalm[2]={false,false};
                for(int32 H=0;H<2;++H)
                {
                    if(L->VaultHands[H].Weight<.999f)continue;++Contacts[H];
                    const FString Side=H==0?TEXT("left_"):TEXT("right_");
                    const FTransform Wrist=Mesh->GetSocketTransform(FName(Side+TEXT("wrist")),RTS_World);
                    const FVector Palm=Wrist.GetLocation()+Wrist.GetRotation().RotateVector(A.Hands[H].PalmOffset);
                    const FVector GoalPalm=L->VaultHandGoals[H].TransformPosition(A.Hands[H].PalmOffset);
                    Palms[H]=Palm;HasPalm[H]=true;
                    NormalError[H]=FMath::Max(NormalError[H],float(FMath::Abs(1.f+Wrist.GetRotation().RotateVector(A.Hands[H].PalmNormal).Z)));
                    Errors[H]=FVector::Dist(Palm,GoalPalm);PalmError[H]=FMath::Max(PalmError[H],Errors[H]);
                    const float Length=FVector::Dist(Mesh->GetSocketLocation(FName(Side+TEXT("shoulder"))),Mesh->GetSocketLocation(FName(Side+TEXT("elbow"))))+FVector::Dist(Mesh->GetSocketLocation(FName(Side+TEXT("elbow"))),Wrist.GetLocation());
                    if(ArmLength[H]==0)ArmLength[H]=Length;ArmChange[H]=FMath::Max(ArmChange[H],FMath::Abs(Length-ArmLength[H]));
                    for(const TCHAR* Digit:{TEXT("index"),TEXT("middle"),TEXT("pinky")})for(int32 J=1;J<=3;++J)
                        MinFingers=FMath::Min(MinFingers,float(Mesh->GetSocketLocation(FName(Side+Digit+FString::FromInt(J))).Z-Height-.7f));
                }
                if(Height==65.f && Yaw==0.f && Rate==0 && FMath::Abs(L->VaultClock-1.083333f)<.001f)
                {
                    const auto P=A.Sample(L->VaultClock);
                    for(FName B:{FName(TEXT("left_shoulder")),FName(TEXT("left_elbow")),FName(TEXT("left_wrist")),FName(TEXT("left_ring3")),FName(TEXT("left_middle3"))})
                    {
                        const FVector Actual=Mesh->GetSocketLocation(B),Expected=L->VaultPoint(P.Body[A.BodyBones.IndexOfByKey(B)],L->VaultClock,false);
                        AddInfo(FString::Printf(TEXT("VAULT_RENDER_BONE %s actual=%s expected=%s diff=%.4f"),*B.ToString(),*Actual.ToString(),*Expected.ToString(),FVector::Dist(Actual,Expected)));
                    }
                }
                if(FParse::Param(FCommandLine::Get(),TEXT("EgoVaultCapture")) && Height==80.f && Yaw==0.f && Rate==0 && L->VaultClock<1.f)
                {
                    FString Line=FString::Printf(TEXT("VAULT_PALM_PHASE %.4f"),L->VaultClock);
                    for(int32 H=0;H<2;++H)
                    {
                        const FString Side=H==0?TEXT("left_"):TEXT("right_");
                        const auto W=Mesh->GetSocketTransform(FName(Side+TEXT("wrist")),RTS_World);
                        Line+=FString::Printf(TEXT(" %s w=%.3f normal=%s wrist=%s"),*Side,L->VaultHands[H].Weight,*W.GetRotation().RotateVector(A.Hands[H].PalmNormal).ToString(),*(W.GetLocation()+FVector(1600,-100,-80)).ToString());
                    }
                    AddInfo(Line);
                }
                float Clearance=MAX_flt;
                if(L->VaultStarted && L->VaultClock>0.f)
                {
                    const auto* Render=Mesh->GetSkeletalMeshAsset()->GetResourceForRendering();const auto* Weights=Mesh->GetSkinWeightBuffer(0);
                    if(Render && Weights && !Render->LODRenderData.IsEmpty())
                    {
                        TArray<FMatrix44f> Matrices;Mesh->CacheRefToLocalMatrices(Matrices);TArray<FVector3f> Vertices;
                        USkinnedMeshComponent::ComputeSkinnedPositions(Mesh,Vertices,Matrices,Render->LODRenderData[0],*Weights);
                        if(FParse::Param(FCommandLine::Get(),TEXT("EgoVaultCapture")) && (Height==65.f || Height==80.f) && Yaw==0.f && Rate==0 &&
                            (FMath::Abs(L->VaultClock-.533333f)<.001f || FMath::Abs(L->VaultClock-1.083333f)<.001f || FMath::Abs(L->VaultClock-1.483333f)<.001f || (Height==80.f && L->VaultClock<.86f && L->VaultClock>.29f)))
                        {
                            const auto* Indices=Render->LODRenderData[0].MultiSizeIndexContainer.GetIndexBuffer();
                            FBufferArchive Data;uint32 Magic=0x564C4142,V=Vertices.Num(),N=1,FPS=60,NI=Indices->Num();Data<<Magic<<V<<N<<FPS<<NI;
                            for(uint32 J=0;J<NI;++J){uint32 K=Indices->Get(J);Data<<K;}
                            for(const auto& Vertex:Vertices)
                            {
                                const FVector P=Mesh->GetComponentTransform().TransformPosition(FVector(Vertex))+FVector(1600,-100,0);
                                float X=P.X,Y=P.Y,Z=P.Z;Data<<X<<Y<<Z;
                            }
                            FFileHelper::SaveArrayToFile(Data,*(FPaths::ProjectSavedDir()/FString::Printf(TEXT("AutoLocomotion/vault_box_skin_h%.0f_t%04d.bin"),Height,FMath::RoundToInt(L->VaultClock*1000))));
                        }
                        // Independent anatomical landmarks on SMPL_walk_001
                        // LOD0: visible palmar pads versus dorsal metacarpals.
                        // This deliberately does not reuse A.Hands.PalmNormal;
                        // the old normal could be inverted and still pass IK.
                        constexpr int32 Palmar[2][4]={{5288,5300,5482,5298},{7969,7971,7968,7498}};
                        constexpr int32 Dorsal[2][4]={{5357,5354,5462,5458},{7945,7944,7947,7943}};
                        if(!TestEqual(TEXT("Anatomical landmark mesh topology"),Vertices.Num(),11314))return false;
                        for(int32 H=0;H<2;++H)if(HasPalm[H])
                        {
                            FVector Pad=FVector::ZeroVector,Back=FVector::ZeroVector;
                            for(int32 J=0;J<4;++J){Pad+=FVector(Vertices[Palmar[H][J]]);Back+=FVector(Vertices[Dorsal[H][J]]);}
                            const FVector Outward=Mesh->GetComponentTransform().TransformVectorNoScale(Pad-Back).GetSafeNormal();
                            PalmSideZ[H]=FMath::Max(PalmSideZ[H],float(Outward.Z));
                        }
                        float PalmGap[2]={MAX_flt,MAX_flt};
                        for(const auto& V:Vertices)
                        {
                            const FVector P=Mesh->GetComponentTransform().TransformPosition(FVector(V));
                            for(int32 H=0;H<2;++H)if(HasPalm[H] && FVector::DistSquared2D(P,Palms[H])<9.f && FMath::Abs(P.Z-Height)<8.f)
                                PalmGap[H]=FMath::Min(PalmGap[H],float(P.Z-Height));
                            if(FMath::Abs(P.X+1600)<Depth*.5f-.2f && FMath::Abs(P.Y-100)<119.8f)
                                Clearance=FMath::Min(Clearance,float(P.Z-Height));
                        }
                        for(int32 H=0;H<2;++H)if(HasPalm[H])MaxPalmGap[H]=FMath::Max(MaxPalmGap[H],PalmGap[H]);
                        if(Clearance<MinSkin)
                        {
                            MinSkin=Clearance;BadPhase=L->VaultClock;
                            for(const auto& V:Vertices){const FVector P=Mesh->GetComponentTransform().TransformPosition(FVector(V));if(FMath::Abs(P.X+1600)<Depth*.5f-.2f && FMath::Abs(P.Y-100)<119.8f && FMath::IsNearlyEqual(float(P.Z-Height),Clearance,.001f)){MinPoint=P;break;}}
                            float Closest=MAX_flt;for(int32 B=0;B<Mesh->GetNumBones();++B){const float D=FVector::DistSquared(MinPoint,Mesh->GetBoneTransform(B).GetLocation());if(D<Closest){Closest=D;NearBone=Mesh->GetBoneName(B);}}
                        }
                    }
                }
                CSV+=FString::Printf(TEXT("%.0f,%.0f,%d,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f\n"),Height,Yaw,Rate,L->VaultClock,L->VaultHands[0].Weight,L->VaultHands[1].Weight,Errors[0],Errors[1],Clearance);
            }
            AddInfo(FString::Printf(TEXT("VAULT_BOX_CONTACT height=%.0f yaw=%.0f rate=%d contacts=%d/%d error=%.4f/%.4f skin=%.4f fingers=%.4f lowering=%.1f error=%s"),Height,Yaw,Rate,Contacts[0],Contacts[1],PalmError[0],PalmError[1],MinSkin,MinFingers,L->VaultSupportLowering,*L->Status.Error));
            AddInfo(FString::Printf(TEXT("VAULT_SKIN_MIN phase=%.4f bone=%s point=%s"),BadPhase,*NearBone.ToString(),*MinPoint.ToString()));
            AddInfo(FString::Printf(TEXT("VAULT_PALM_SURFACE gap=%.4f/%.4f normal_error=%.6f/%.6f"),MaxPalmGap[0],MaxPalmGap[1],NormalError[0],NormalError[1]));
            AddInfo(FString::Printf(TEXT("VAULT_ANATOMICAL_PALM outward_z=%.4f/%.4f"),PalmSideZ[0],PalmSideZ[1]));
            TestTrue(TEXT("Actual left palm pad faces down; hand back faces up"),PalmSideZ[0]<-.85f);
            TestTrue(TEXT("Actual right palm pad faces down; hand back faces up"),PalmSideZ[1]<-.85f);
            TestTrue(TEXT("Visible palm pads lie on the top surface"),MaxPalmGap[0]<.5f && MaxPalmGap[1]<.5f && NormalError[0]<.002f && NormalError[1]<.002f);
            TestTrue(TEXT("Both palms physically reach support"),Contacts[0]>0 && Contacts[1]>0 && PalmError[0]<1 && PalmError[1]<1);
            TestTrue(TEXT("Skin does not penetrate the obstacle throughout traversal"),MinSkin!=MAX_flt && MinSkin>=-.1f);
            TestTrue(TEXT("Finger joints clear the support"),MinFingers>=-.5f);
            TestTrue(TEXT("Arms do not stretch"),ArmChange[0]<.1f && ArmChange[1]<.1f);
            TestTrue(TEXT("Traversal reaches landing without reversal"),!Reversed && L->Status.Error.IsEmpty() && !L->VaultActive && C->GetActorLocation().Equals(Landing,.2));
            TestTrue(TEXT("Navigation survives vault"),F->GetStatus()==EPathFollowingStatus::Moving && F->GetCurrentRequestId()==ID);
            if(L->VaultActive)L->FinishVault(false);AI->StopMovement();
        }
    }
    const FString Out=FPaths::ProjectSavedDir()/TEXT("AutoLocomotion/vault_box_v03_contacts.csv");FFileHelper::SaveStringToFile(CSV,*Out);
    AddInfo(FString::Printf(TEXT("VAULT_ADAPTATION_PLAYBACK executed=%d rejected=%d"),Executed,Rejected));
    Obstacle->SetActorTransform(Original);Nav->Build();Recast->EnsureBuildCompletion();
    Catalog->VaultProfile->Action=OriginalAction;L->Disable();C->Destroy();AI->Destroy();return true;
}
#endif
