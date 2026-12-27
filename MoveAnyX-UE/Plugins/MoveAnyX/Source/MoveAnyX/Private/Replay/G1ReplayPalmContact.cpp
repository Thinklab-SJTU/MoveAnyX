#include "G1ReplayActor.h"
#include "HumanoidRig.h"
#include "Engine/SkeletalMesh.h"
#include "Components/PoseableMeshComponent.h"
#include "ProceduralMeshComponent.h"
#include "Dom/JsonObject.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"

namespace
{
// Anatomical palm coordinates from MCP joints, not rig-local axis guesses.
struct FPalmCoordinates
{
    FVector Wrist,Forward,Across,Normal;
    double Length=0.0,LowY=0.0,HighY=0.0;
};

FName PalmLandmark(const UPoseableMeshComponent* Mesh, FName Role)
{
    const USkeletalMesh* Asset=Mesh ? Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()) : nullptr;
    return Asset ? HumanoidRig::ResolveBone(*Asset,Role) : NAME_None;
}

bool PalmCoordinates(UPoseableMeshComponent* Mesh,bool bLeft,const FQuat& Semantic,FPalmCoordinates& Out)
{
    const FName Wrist=PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,TEXT("wrist")));
    if(Wrist.IsNone()) return false;
    Out.Wrist=Mesh->GetSocketTransform(Wrist,RTS_Actor).GetLocation();
    TArray<FVector> Bases;
    for(const TCHAR* Digit : {TEXT("index1"),TEXT("middle1"),TEXT("ring1"),TEXT("pinky1")})
    {
        const FName Bone=PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,Digit));
        if(!Bone.IsNone()) Bases.AddUnique(Mesh->GetSocketTransform(Bone,RTS_Actor).GetLocation());
    }
    Out.Forward=Semantic.GetAxisX();
    Out.Across=Semantic.GetAxisY();
    Out.Normal=Semantic.GetAxisZ()*(bLeft?-1.0:1.0);
    if(Bases.Num()<2) return true; // Rigid palm extent is measured from its skin below.
    FVector Center=FVector::ZeroVector;
    for(const FVector& P:Bases)Center+=P/Bases.Num();
    Out.Length=(Center-Out.Wrist).Size();
    if(Out.Length<=KINDA_SMALL_NUMBER) return true;
    Out.Forward=(Center-Out.Wrist).GetSafeNormal();
    Out.Across=Bases[0]-Bases[1];
    Out.Across=(Out.Across-Out.Forward*FVector::DotProduct(Out.Across,Out.Forward)).GetSafeNormal();
    // Across points toward the thumb. Mirroring changes the cross-product sign.
    Out.Normal=FVector::CrossProduct(Out.Forward,Out.Across)*(bLeft?-1.0:1.0);
    Out.LowY=TNumericLimits<double>::Max();Out.HighY=-Out.LowY;
    for(const FVector& P:Bases)
    {
        const double Y=FVector::DotProduct(P-Out.Wrist,Out.Across);
        Out.LowY=FMath::Min(Out.LowY,Y);Out.HighY=FMath::Max(Out.HighY,Y);
    }
    const double Padding=0.07*Out.Length;
    Out.LowY-=Padding;Out.HighY+=Padding;
    return Out.Length>1.0&&!Out.Normal.IsNearlyZero()
        &&Out.HighY-Out.LowY>1.0;
}

FVector Mean(const TArray<FVector>& Points)
{
    FVector Sum=FVector::ZeroVector;
    for(const FVector& P:Points)Sum+=P;
    return Sum/FMath::Max(Points.Num(),1);
}

// Least-squares fit of the actual skin patch, retaining the palmar-side sign.
FVector PatchNormal(const TArray<FVector>& Points,const FPalmCoordinates& Frame)
{
    const FVector Center=Mean(Points);
    double XX=0,XY=0,YY=0,XZ=0,YZ=0;
    for(const FVector& P:Points)
    {
        const FVector D=P-Center;
        const double X=FVector::DotProduct(D,Frame.Forward);
        const double Y=FVector::DotProduct(D,Frame.Across);
        const double Z=FVector::DotProduct(D,Frame.Normal);
        XX+=X*X;XY+=X*Y;YY+=Y*Y;XZ+=X*Z;YZ+=Y*Z;
    }
    const double Determinant=XX*YY-XY*XY;
    if(Determinant<1e-6)return Frame.Normal;
    const double A=(XZ*YY-YZ*XY)/Determinant;
    const double B=(YZ*XX-XZ*XY)/Determinant;
    return (Frame.Normal-Frame.Forward*A-Frame.Across*B).GetSafeNormal();
}

}

bool AG1ReplayActor::ReadGroundedPalmPatch(UPoseableMeshComponent* Mesh,bool bLeft,
    TArray<FVector>& Samples,FVector& Normal,FVector& Forward)
{
    FPalmCoordinates Frame;
    FQuat Semantic;
    if(!SemanticPalmFrame(Mesh,bLeft,Semantic)||!PalmCoordinates(Mesh,bLeft,Semantic,Frame))return false;
    FHandSurfaceVertexCache& Cache=Mesh==SourceSkeletalMesh
        ?SourceHandSurfaceCache:TargetHandSurfaceCache;
    TArray<int32>& Selected=bLeft?Cache.LeftPalmPatchIndices:Cache.RightPalmPatchIndices;
    if(Selected.IsEmpty())
    {
        // Spatially distributed material landmarks on the PALM, excluding all
        // distal fingers. Fixed indices prevent nearest-point identity sliding.
        constexpr int32 NX=4,NY=3;
        int32 Best[NX*NY];double Height[NX*NY];
        for(int32 K=0;K<NX*NY;++K){Best[K]=INDEX_NONE;Height[K]=-DBL_MAX;}
        // A folded robot finger can spatially overlap the palm rectangle.
        // Its vertices must never be selected as palm support landmarks.
        const auto& PalmVertices=bLeft?Cache.LeftRigidPalmVertexIndices:Cache.RightRigidPalmVertexIndices;
        const auto& Vertices=PalmVertices;
        if(Frame.Length<=KINDA_SMALL_NUMBER)
        {
            Frame.LowY=DBL_MAX;Frame.HighY=-DBL_MAX;
            for(const int32 Index:Vertices)
            {
                FVector P;
                if(!GetHandSurfaceVertexActorPosition(Mesh,Index,P))continue;
                const FVector Offset=P-Frame.Wrist;
                Frame.Length=FMath::Max(Frame.Length,FVector::DotProduct(Offset,Frame.Forward));
                const double Y=FVector::DotProduct(Offset,Frame.Across);
                Frame.LowY=FMath::Min(Frame.LowY,Y);
                Frame.HighY=FMath::Max(Frame.HighY,Y);
            }
        }
        if(Frame.Length<=KINDA_SMALL_NUMBER || Frame.HighY-Frame.LowY<=KINDA_SMALL_NUMBER)return false;
        const double X0=0.25*Frame.Length,X1=0.85*Frame.Length;
        const double Y0=FMath::Lerp(Frame.LowY,Frame.HighY,.12);
        const double Y1=FMath::Lerp(Frame.LowY,Frame.HighY,.88);
        for(const int32 Index:Vertices)
        {
            FVector P;
            if(!GetHandSurfaceVertexActorPosition(Mesh,Index,P))continue;
            const FVector D=P-Frame.Wrist;
            const double X=FVector::DotProduct(D,Frame.Forward);
            const double Y=FVector::DotProduct(D,Frame.Across);
            const double Z=FVector::DotProduct(D,Frame.Normal);
            if(X<X0||X>=X1||Y<Y0||Y>=Y1)continue;
            const int32 Bin=FMath::Clamp(int32((X-X0)/(X1-X0)*NX),0,NX-1)*NY
                +FMath::Clamp(int32((Y-Y0)/(Y1-Y0)*NY),0,NY-1);
            if(Z>Height[Bin]){Height[Bin]=Z;Best[Bin]=Index;}
        }
        for(int32 K=0;K<NX*NY;++K)if(Best[K]!=INDEX_NONE)Selected.Add(Best[K]);
    }
    Samples.Reset();
    for(const int32 Index:Selected)
    {
        FVector P;if(GetHandSurfaceVertexActorPosition(Mesh,Index,P))Samples.Add(P);
    }
    if(Samples.Num()<4)return false;
    Normal=PatchNormal(Samples,Frame);
    Forward=Frame.Forward;
    return true;
}

FVector AG1ReplayActor::FitGroundedPalmPatch(UPoseableMeshComponent* Mesh,int32 ObjectIndex,
    const FTransform& Object,double GripAlpha,bool bLeft)
{
    const int32 Track=Mesh==SourceSkeletalMesh?0:1;
    FHandContactState& Hand=bLeft?GripTracks[Track].LeftHandState:GripTracks[Track].RightHandState;
    TArray<FVector> Samples;
    FVector Normal,Forward;
    if(!ReadGroundedPalmPatch(Mesh,bLeft,Samples,Normal,Forward))return FVector::ZeroVector;
    if(!Hand.bHasFace||!Hand.bHasObjectAnchor)return FVector::ZeroVector;
    const FName Wrist=PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,TEXT("wrist")));
    const int32 WristIndex=Mesh->GetBoneIndex(Wrist);
    const FTransform WristPose=Mesh->GetSocketTransform(Wrist,RTS_Actor);
    const FQuat AuthoredWrist=GetGroundedWristRotation(Mesh,bLeft,Object.GetRotation());
    const FQuat ToAuthored=(AuthoredWrist*WristPose.GetRotation().Inverse()).GetNormalized();
    Normal=ToAuthored.RotateVector(Normal);
    Forward=ToAuthored.RotateVector(Forward);
    const FVector Center=ObjectLocalCenters[ObjectIndex],Half=ObjectLocalHalfExtents[ObjectIndex];
    const FVector PatchCenter=Mean(Samples);
    const FVector Anchor=Hand.ObjectAnchorLocal-Center;
    // HOI Nav binds a specific skin vertex. A centre-of-palm target alone
    // can slide that vertex along the face even with perfect normal contact.
    FVector MaterialPoint=FVector::ZeroVector;
    const bool bMaterial=GripTracks[Track].bNavigationStanceAuthoritative
        &&Hand.bHasSurfaceVertex&&GetHandSurfaceVertexActorPosition(Mesh,Hand.SurfaceVertexIndex,MaterialPoint);
    const FVector PalmNormal=Object.InverseTransformVectorNoScale(Normal);
    const bool bNavPatch=GripTracks[Track].bNavigationStanceAuthoritative;
    const FVector Shoulder=Object.InverseTransformPosition(Mesh->GetSocketTransform(
        PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,bNavPatch?TEXT("shoulder"):TEXT("shoulder_base"))),
        RTS_Actor).GetLocation())-Center;
    int32 Axis=Hand.PalmFaceAxis;
    double Sign=Hand.PalmFaceSign;
    if(Axis==INDEX_NONE)
    {
        double Best=DBL_MAX;
        // A fixed material point must lie on the plane that seats the pad.
        // At an edge the same point belongs to several planes. Use reach
        // and the palm normal to resolve that remaining choice.
        double ClosestPlane=DBL_MAX;
        if(bMaterial)
            for(int32 A=0;A<3;++A)
                for(double S:{-1.,1.})
                {
                    FVector N=FVector::ZeroVector;N[A]=S;
                    if(Object.TransformVectorNoScale(N).Z>=-.8)
                        ClosestPlane=FMath::Min(ClosestPlane,FMath::Abs(Anchor[A]-S*Half[A]));
                }
        const double PalmSpan=FMath::Max(2.,(PatchCenter-WristPose.GetLocation()).Size());
        for(int32 Candidate=0;Candidate<3;++Candidate)
            for(const double Side:{-1.,1.})
            {
                FVector Out=FVector::ZeroVector;Out[Candidate]=Side;
                if(FVector::DotProduct(Object.TransformVectorNoScale(Out),FVector::UpVector)<-.8)continue;
                const double Move=FMath::Abs(Anchor[Candidate]-Side*Half[Candidate]);
                if(bMaterial&&Move>ClosestPlane+.03)continue;
                const double Away=FMath::Max(0.,Half[Candidate]-Side*Shoulder[Candidate]);
                const double Score=PalmNormal[Candidate]*Side+(.35*Move+.12*Away)/PalmSpan;
                if(Score<Best){Best=Score;Axis=Candidate;Sign=Side;}
            }
    }
    const auto AlignPalm=[&](int32 Face,double Side,double Heading,const FVector2D& Tilt)
    {
        FVector Out=FVector::ZeroVector;
        Out[Face]=Side;
        const FVector In=-Object.TransformVectorNoScale(Out);
        const FVector Tangent=FVector::VectorPlaneProject(Forward,In);
        const FQuat Alignment=Tangent.IsNearlyZero()
            ?FQuat::FindBetweenNormals(Normal,In)
            :(FRotationMatrix::MakeFromZX(In,Tangent).ToQuat()
                *FRotationMatrix::MakeFromZX(Normal,Forward).ToQuat().Inverse()).GetNormalized();
        const FQuat HeadingAlignment=(FQuat(In,FMath::DegreesToRadians(Heading))*Alignment).GetNormalized();
        const FVector Along=FVector::VectorPlaneProject(HeadingAlignment.RotateVector(Forward),In).GetSafeNormal();
        const FVector Across=FVector::CrossProduct(In,Along);
        return (FQuat(Across,FMath::DegreesToRadians(Tilt.Y))
            *FQuat(Along,FMath::DegreesToRadians(Tilt.X))*HeadingAlignment).GetNormalized();
    };
    if(!Hand.PalmPatchAnchor.IsSet()&&GripAlpha>=.5)
    {
        // Search in the object frame with the pad on the surface and the
        // complete hand outside it. A curled thumb can clear an edge if the
        // palm heading and its tangential position are solved together.
        const auto& Cache=Track==0?SourceHandSurfaceCache:TargetHandSurfaceCache;
        const auto& Vertices=bLeft?Cache.LeftVertexIndices:Cache.RightVertexIndices;
        TSet<int32> Articulated;
        for(const auto& Digit:Cache.DigitVertices[bLeft?0:1])
            for(const int32 Vertex:Digit.Value)Articulated.Add(Vertex);
        TArray<FVector> HandPoints;
        HandPoints.Reserve(Vertices.Num());
        TSet<FIntVector> Occupied;
        for(const int32 Index:Vertices)
        {
            // Include the current digit pose in the approach clearance test.
            // A palm-only fit may otherwise be pushed off its face by a thumb.
            if(!bNavPatch&&Articulated.Contains(Index))continue;
            FVector Point;
            if(!GetHandSurfaceVertexActorPosition(Mesh,Index,Point))continue;
            const FVector Local=Point-PatchCenter;
            const FIntVector Cell(FMath::FloorToInt(Local.X*4.),FMath::FloorToInt(Local.Y*4.),
                FMath::FloorToInt(Local.Z*4.));
            if(Occupied.Contains(Cell))continue;
            Occupied.Add(Cell);
            HandPoints.Add(Local);
        }
        const FName Elbow=PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,TEXT("elbow")));
        const FVector ElbowLocal=Object.InverseTransformPosition(
            Mesh->GetSocketTransform(Elbow,RTS_Actor).GetLocation())-Center;
        const FVector WristLocal=Object.InverseTransformPosition(WristPose.GetLocation())-Center;
        const double UpperLength=(Shoulder-ElbowLocal).Size();
        const double LowerLength=(ElbowLocal-WristLocal).Size();
        const double Reach=UpperLength+LowerLength;
        double Best=DBL_MAX;
        const int32 Face=Axis;
        const double Side=Sign;
        {
                const int32 U=(Face+1)%3,V=(Face+2)%3;
                for(const double Heading:{0.,-12.,12.,-25.,25.})
                for(const FVector2D Tilt:{FVector2D(0.,0.),FVector2D(-9.,0.),FVector2D(9.,0.),
                    FVector2D(0.,-9.),FVector2D(0.,9.)})
                {
                    const double PoseCost=.045*FMath::Abs(Heading)+.045*Tilt.Size();
                    if(PoseCost>=Best)continue;
                    const FQuat CandidateRotation=AlignPalm(Face,Side,Heading,Tilt);
                    const FQuat Loaded=(CandidateRotation*ToAuthored).GetNormalized();
                    const auto ToLocal=[&](const FVector& Pos)
                    { return Object.InverseTransformVectorNoScale(Loaded.RotateVector(Pos)); };
                    FVector Lower=-Half,Upper=Half;
                    double Support=0.;
                    TArray<FVector,TInlineAllocator<12>> PadOffsets;
                    for(const FVector& Sample:Samples)
                    {
                        const FVector Offset=ToLocal(Sample-PatchCenter);
                        Lower=Lower.ComponentMax(-Half-Offset);
                        Upper=Upper.ComponentMin(Half-Offset);
                        Support=FMath::Max(Support,-Side*Offset[Face]);
                        PadOffsets.Add(Offset);
                    }
                    double Area=0.;
                    TArray<FVector2D,TInlineAllocator<12>> Near;
                    for(const FVector& P:PadOffsets)
                        if(Side*P[Face]+Support<=.49)Near.Emplace(P[U],P[V]);
                    for(int32 A=0;A<Near.Num();++A)
                        for(int32 B=A+1;B<Near.Num();++B)
                            for(int32 C=B+1;C<Near.Num();++C)
                                Area=FMath::Max(Area,.5*FMath::Abs(FVector2D::CrossProduct(
                                    Near[B]-Near[A],Near[C]-Near[A])));
                    const double CoverageCost=.7*FMath::Max(0.,3.-Area);
                    for(const int32 A:{U,V})
                        if(Lower[A]>Upper[A])Lower[A]=Upper[A]=(Lower[A]+Upper[A])*.5;
                    TArray<FVector> Offsets;
                    Offsets.Reserve(HandPoints.Num());
                    for(const FVector& P:HandPoints)
                    {
                        const FVector Offset=ToLocal(P);
                        if(Side*Offset[Face]+Support<-.03)Offsets.Add(Offset);
                    }
                    const FVector WristOffset=ToLocal(WristPose.GetLocation()-PatchCenter);
                    const FVector PadGoal=bMaterial?Anchor-ToLocal(MaterialPoint-PatchCenter):Anchor;
                    const FVector ForwardLocal=Object.InverseTransformVectorNoScale(
                        CandidateRotation.RotateVector(Forward));
                    const auto Coordinates=[&](int32 A)
                    {
                        return TArray<double,TInlineAllocator<7>>{
                            FMath::Clamp(PadGoal[A],Lower[A],Upper[A]),
                            FMath::Clamp(Shoulder[A]-WristOffset[A],Lower[A],Upper[A]),
                            Lower[A],FMath::Lerp(Lower[A],Upper[A],.25), (Lower[A]+Upper[A])*.5,
                            FMath::Lerp(Lower[A],Upper[A],.75),Upper[A]};
                    };
                    for(const double X:Coordinates(U))
                        for(const double Y:Coordinates(V))
                        {
                            FVector Candidate=FVector::ZeroVector;
                            Candidate[Face]=Side*(Half[Face]+Support+.01);
                            Candidate[U]=X;Candidate[V]=Y;
                            const FVector ReachVector=Candidate+WristOffset-Shoulder;
                            const double Distance=ReachVector.Size();
                            const double ReachError=FMath::Max(0.,Distance-Reach+.5);
                            const double Backfold=FMath::Max(0.,-FVector::DotProduct(
                                ReachVector.GetSafeNormal(),ForwardLocal));
                            double Score=PoseCost+CoverageCost+3.*ReachError+3.*Backfold
                                +(bMaterial?.85:.12)*(Candidate-PadGoal).Size();
                            if(Score>=Best)continue;
                            double ClearanceShift=0.;
                            for(const FVector& Offset:Offsets)
                            {
                                const FVector P=Candidate+Offset;
                                if((Half-P.GetAbs()).GetMin()>.03)
                                    ClearanceShift=FMath::Max(ClearanceShift,Half[Face]-Side*P[Face]-.03);
                            }
                            Score+=8.*ClearanceShift;
                            if(Score>=Best)continue;
                            Best=Score;
                            Hand.PalmPatchAnchor=Candidate;
                            Hand.PalmHeadingDegrees=Heading;
                            Hand.PalmTiltDegrees=Tilt;
                        }
                }
            }
        Hand.PalmFaceAxis=Axis;Hand.PalmFaceSign=Sign;
    }
    const FQuat Align=AlignPalm(Axis,Sign,Hand.PalmHeadingDegrees,Hand.PalmTiltDegrees);
    FQuat Goal=FQuat::Slerp(AuthoredWrist,Align*AuthoredWrist,GripAlpha).GetNormalized();
    const auto& Previous=InteractionPreviousFinalComponentPose[Track];
    if(!bInteractionFirstFrame&&Previous.IsValidIndex(WristIndex))
    {
        const FQuat Prior=Mesh->GetRelativeTransform().GetRotation()*Previous[WristIndex].GetRotation();
        const double Angle=Prior.AngularDistance(Goal);
        const double Limit=FMath::DegreesToRadians(300./FMath::Max(1.,double(FramesPerSecond)));
        if(Angle>Limit)Goal=FQuat::Slerp(Prior,Goal,Limit/Angle).GetNormalized();
    }
    const FQuat Correction=(Goal*WristPose.GetRotation().Inverse()).GetNormalized();
    const FVector Lever=Correction.RotateVector(PatchCenter-WristPose.GetLocation());
    const FVector Current=Object.InverseTransformPosition(WristPose.GetLocation()+Lever)-Center;
    FVector Low=FVector::ZeroVector,High=FVector::ZeroVector;
    for(const FVector& Point:Samples)
    {
        const FVector Offset=Object.InverseTransformVectorNoScale(Correction.RotateVector(Point-PatchCenter));
        Low=Low.ComponentMin(Offset);
        High=High.ComponentMax(Offset);
    }
    FVector Target=FMath::Lerp(Anchor,Hand.PalmPatchAnchor.Get(Anchor),FMath::SmoothStep(.5,1.,GripAlpha));
    if(bMaterial)
    {
        const FVector PointOffset=Object.InverseTransformVectorNoScale(
            Correction.RotateVector(MaterialPoint-PatchCenter));
        Target=FMath::Lerp(Target,Anchor-PointOffset,GripAlpha);
    }
    Target[Axis]=Sign*(Half[Axis]+0.01)-(Sign>0.?Low[Axis]:High[Axis]);
    for(int32 I=0;I<3;++I)
    {
        if(I==Axis)continue;
        const double Min=-Half[I]-Low[I],Max=Half[I]-High[I];
        Target[I]=Min<=Max?FMath::Clamp(Target[I],Min,Max):(Min+Max)*0.5;
    }
    if(Hand.DisplayedPalmInObject.IsSet())
    {
        // Start at the last feasible result in the moving prop frame. When a
        // thumb blocks a palm, repeatedly chasing the uncorrected target
        // causes the clearance solver to change branches on adjacent frames.
        const FVector PriorPalm=Hand.DisplayedPalmInObject.GetValue();
        const FVector Step=(Target-PriorPalm).GetClampedToMaxSize(32./FMath::Max(1.,double(FramesPerSecond)));
        Target=FMath::Lerp(Target,PriorPalm+Step,GripAlpha);
    }
    const FVector Desired=Object.TransformPosition(Center+FMath::Lerp(Current,Target,GripAlpha));
    FTransform Authored=Object;
    Authored.SetLocation(Object.GetLocation()-TaskObjectOffset);
    double ContactError=0.,Alpha=0.;
    FVector ErrorActor,DesiredActor,SolvedLever;
    if(!ApplyTaskObjectHandIK(Mesh,Authored,Center,Half,bLeft,ContactError,Alpha,ErrorActor,DesiredActor,
        SolvedLever,&Desired,&Lever,1.,false,false,nullptr,0.,0.,&Goal))
        return FVector::ZeroVector;
    const FVector Actual=Mesh->GetSocketTransform(Wrist,RTS_Actor).GetLocation()+Lever;
    return (Desired-Actual)*GripAlpha;
}

void AG1ReplayActor::ClearGroundedDigits(UPoseableMeshComponent* Mesh,int32 ObjectIndex,
    const FTransform& Object,double GripAlpha,bool bLeft,const FVector& RemainingPalmReach)
{
    if(GripAlpha<.12)return;
    const int32 Track=Mesh==SourceSkeletalMesh?0:1;
    const FHandContactState& Hand=bLeft?GripTracks[Track].LeftHandState:GripTracks[Track].RightHandState;
    const int32 Face=Hand.PalmFaceAxis;
    if(Face==INDEX_NONE)return;
    const auto& Cache=Track==0?SourceHandSurfaceCache:TargetHandSurfaceCache;
    const auto& Digits=Cache.DigitVertices[bLeft?0:1];
    if(Digits.IsEmpty()||!RefreshHandSurfaceVertices(Mesh,true))return;
    const USkeletalMesh* Asset=CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset());
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    const auto& Authored=GroundedAuthoredLocalPose[Track];
    const FVector Half=ObjectLocalHalfExtents[ObjectIndex],Center=ObjectLocalCenters[ObjectIndex];
    const double Sign=Hand.PalmFaceSign;
    FVector Out=FVector::ZeroVector;
    Out[Face]=Sign;
    const FVector Normal=Object.TransformVectorNoScale(Out);
    const FVector Anticipated=Normal*FMath::Clamp(FVector::DotProduct(RemainingPalmReach,Normal),-2.,0.);
    bool bChanged=false;
    for(const auto& Digit:Digits)
    {
        const int32 Bone=Digit.Key;
        const int32 Parent=Ref.GetParentIndex(Bone);
        if(Parent==INDEX_NONE||!Authored.IsValidIndex(Bone))continue;
        const FTransform Joint=Mesh->GetSocketTransform(Ref.GetBoneName(Bone),RTS_Actor);
        const FQuat ParentRotation=Mesh->GetSocketTransform(Ref.GetBoneName(Parent),RTS_Actor).GetRotation();
        double Depth=0.;
        FVector Witness=FVector::ZeroVector;
        for(const int32 Vertex:Digit.Value)
        {
            FVector P;
            if(!GetHandSurfaceVertexActorPosition(Mesh,Vertex,P))continue;
            const FVector Local=Object.InverseTransformPosition(P+Anticipated)-Center;
            if((Half-Local.GetAbs()).GetMin()<=.015)continue;
            const double Gap=Half[Face]-Sign*Local[Face];
            if(Gap>Depth){Depth=Gap;Witness=P;}
        }
        FQuat Goal=Mesh->BoneSpaceTransforms[Bone].GetRotation();
        if(Depth>.015)
        {
            const FVector Lever=Witness-Joint.GetLocation();
            const double Length=Lever.Size();
            if(Length<.2)continue;
            const FVector RotationAxis=FVector::CrossProduct(Lever,Normal).GetSafeNormal();
            if(RotationAxis.IsNearlyZero())continue;
            const double Elevation=FVector::DotProduct(Lever,Normal);
            const double Angle=(FMath::Asin(FMath::Clamp((Elevation+Depth+.03)/Length,-1.,1.))
                -FMath::Asin(FMath::Clamp(Elevation/Length,-1.,1.)))*GripAlpha;
            Goal=(ParentRotation.Inverse()*FQuat(RotationAxis,Angle)*Joint.GetRotation()).GetNormalized();
            const double Correction=Authored[Bone].GetRotation().AngularDistance(Goal);
            const double Limit=FMath::DegreesToRadians(48.);
            if(Correction>Limit)
                Goal=FQuat::Slerp(Authored[Bone].GetRotation(),Goal,Limit/Correction).GetNormalized();
        }
        if(Mesh->BoneSpaceTransforms[Bone].GetRotation().AngularDistance(Goal)>1.e-5)
        {
            Mesh->BoneSpaceTransforms[Bone].SetRotation(Goal);
            bChanged=true;
        }
    }
    if(bChanged){Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();}
}

FQuat AG1ReplayActor::GetGroundedWristRotation(UPoseableMeshComponent* Mesh,
    bool bLeft,const FQuat& ObjectRotation)const
{
    const bool bSource=Mesh==SourceSkeletalMesh;
    const FName Wrist=PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,TEXT("wrist")));
    const FQuat GripRotation=(ObjectRotation*GripTracks[bSource?0:1].WristInObject[bLeft?0:1]).GetNormalized();
    const int32 ObjectIndex=ObjectRoles.IndexOfByKey(bSource?TEXT("source_object"):TEXT("target_object"));
    const double Alpha=bHasSourceGraspReference
        ? (TaskObjectLatchStates.IsValidIndex(ObjectIndex)
            ?GetTemporalGripAlpha(TaskObjectLatchStates[ObjectIndex],InteractionSample):1.):0.;
    if(Alpha>=1.-UE_SMALL_NUMBER)return GripRotation;
    const auto& Pose=GroundedAuthoredLocalPose[bSource?0:1];
    const USkeletalMesh* Asset=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    if(!Asset||Pose.Num()!=Mesh->BoneSpaceTransforms.Num())
        return Mesh->GetSocketTransform(Wrist,RTS_Actor).GetRotation();
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    FQuat Rotation=FQuat::Identity;
    for(int32 Bone=Mesh->GetBoneIndex(Wrist);Bone!=INDEX_NONE;Bone=Ref.GetParentIndex(Bone))
        Rotation=(Pose[Bone].GetRotation()*Rotation).GetNormalized();
    const FQuat Authored=(Mesh->GetRelativeTransform().GetRotation()*Rotation).GetNormalized();
    // Acquisition and release use the same timeline for wrist orientation
    // and position. An unloaded palm follows the authored animation.
    return FQuat::Slerp(Authored,GripRotation,Alpha).GetNormalized();
}

void AG1ReplayActor::RestoreGroundedHandPose(UPoseableMeshComponent* Mesh)
{
    if(bPreserveTaskAuthoredPose)return;
    const bool bSource=Mesh==SourceSkeletalMesh;
    const auto& Pose=GroundedAuthoredLocalPose[bSource?0:1];
    const USkeletalMesh* Asset=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    if(!Asset||Pose.Num()!=Mesh->BoneSpaceTransforms.Num())return;
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    const int32 ObjectIndex=ObjectRoles.IndexOfByKey(
        bSource?TEXT("source_object"):TEXT("target_object"));
    if(!ObjectParts.IsValidIndex(ObjectIndex))return;
    const FQuat ObjectRotation=ObjectParts[ObjectIndex]->GetComponentTransform()
        .GetRelativeTransform(GetActorTransform()).GetRotation();
    for(const bool bLeft:{true,false})
    {
        const FName Wrist=PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,TEXT("wrist")));
        const int32 WristIndex=Mesh->GetBoneIndex(Wrist);
        if(WristIndex==INDEX_NONE)continue;
        for(int32 Bone=0;Bone<Pose.Num();++Bone)
            for(int32 Parent=Ref.GetParentIndex(Bone);Parent!=INDEX_NONE;Parent=Ref.GetParentIndex(Parent))
                if(Parent==WristIndex)
                {
                    Mesh->BoneSpaceTransforms[Bone].SetRotation(Pose[Bone].GetRotation());
                    break;
                }
        const FQuat ParentRotation=Mesh->GetSocketTransform(
            Ref.GetBoneName(Ref.GetParentIndex(WristIndex)),RTS_Actor).GetRotation();
        Mesh->BoneSpaceTransforms[WristIndex].SetRotation(
            (ParentRotation.Inverse()*GetGroundedWristRotation(Mesh,bLeft,ObjectRotation)).GetNormalized());
        Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
    }
    // The surface pass uses this sampled pose as its anatomical reference.
}

FString AG1ReplayActor::FinishGroundedHandFrame(float DeltaSeconds)
{
    if(!bGroundedObjectInteraction||bPreserveTaskAuthoredPose||!FMath::IsFinite(DeltaSeconds)
        ||DeltaSeconds<=0.)return GetReplayStatus();
    const double Blend=1.-FMath::Exp(-FMath::Min(double(DeltaSeconds),.1)/.105);
    for(int32 Track=0;Track<2;++Track)
    {
        auto* Mesh=Track==0?SourceSkeletalMesh:TargetSkeletalMesh;
        const int32 ObjectIndex=ObjectRoles.IndexOfByKey(Track==0?TEXT("source_object"):TEXT("target_object"));
        if(!Mesh->IsVisible()||!ObjectParts.IsValidIndex(ObjectIndex)||!TaskObjectLatchStates.IsValidIndex(ObjectIndex)
            ||!RefreshHandSurfaceVertices(Mesh,true))continue;
        const auto& Ref=CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
        const auto& Cache=Track==0?SourceHandSurfaceCache:TargetHandSurfaceCache;
        const FTransform Object=ObjectParts[ObjectIndex]->GetComponentTransform().GetRelativeTransform(GetActorTransform());
        FTransform AuthoredObject=Object;
        AuthoredObject.AddToTranslation(-TaskObjectOffset);
        const FVector Center=ObjectLocalCenters[ObjectIndex],Half=ObjectLocalHalfExtents[ObjectIndex];
        const double Grip=GetTemporalGripAlpha(TaskObjectLatchStates[ObjectIndex],InteractionSample);
        auto& Previous=GroundedDisplayedLocalPose[Track];
        const bool bNavigation=GripTracks[Track].bNavigationStanceAuthoritative;
        for(const bool bLeft:{true,false})
        {
            auto& Hand=bLeft?GripTracks[Track].LeftHandState:GripTracks[Track].RightHandState;
            const auto& HandVertices=bLeft?Cache.LeftVertexIndices:Cache.RightVertexIndices;
            const auto& PalmVertices=bLeft?Cache.LeftPalmPatchIndices:Cache.RightPalmPatchIndices;
            const int32 Face=Hand.PalmFaceAxis;
            const auto Depth=[&]()
            {
                double Maximum=0.;
                for(const int32 Vertex:HandVertices)
                {
                    FVector P;
                    if(GetHandSurfaceVertexActorPosition(Mesh,Vertex,P))
                    {
                        const FVector Local=Object.InverseTransformPosition(P)-Center;
                        Maximum=FMath::Max(Maximum,(Half-Local.GetAbs()).GetMin());
                    }
                }
                return Maximum;
            };
            const auto NearPalm=[&](double& Separation)
            {
                int32 Count=0;
                Separation=DBL_MAX;
                if(Face==INDEX_NONE)return Count;
                for(const int32 Vertex:PalmVertices)
                {
                    FVector P;
                    if(!GetHandSurfaceVertexActorPosition(Mesh,Vertex,P))continue;
                    const FVector Local=Object.InverseTransformPosition(P)-Center;
                    const double Gap=Local[Face]*Hand.PalmFaceSign-Half[Face];
                    const int32 U=(Face+1)%3,V=(Face+2)%3;
                    if(FMath::Abs(Local[U])>Half[U]+.01||FMath::Abs(Local[V])>Half[V]+.01)continue;
                    if(Gap>=-.1&&Gap<=.5)++Count;
                    Separation=FMath::Min(Separation,Gap);
                }
                return Count;
            };
            const int32 Shoulder=Ref.FindBoneIndex(PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,
                bNavigation?TEXT("shoulder"):TEXT("shoulder_base"))));
            const int32 Wrist=Ref.FindBoneIndex(PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,TEXT("wrist"))));
            const auto WristInObject=[&]()
            {
                return Mesh->GetSocketTransform(Ref.GetBoneName(Wrist),RTS_Actor).GetRelativeTransform(Object);
            };
            const auto ConstrainNavigationArm=[&]()
            {
                if(!bNavigation||Shoulder==INDEX_NONE||Wrist==INDEX_NONE)return;
                // Filtering and palm IK can put the elbow outside
                // the range of the last displayed pose. Re-aim
                // the limited chain before scoring the actual skin.
                const auto Component=[&](int32 Bone)
                {
                    return Mesh->GetSocketTransform(Ref.GetBoneName(Bone),RTS_Component);
                };
                const FTransform Goal=Component(Wrist);
                ClampReplayHinges(Mesh,bLeft?0:1);
                const FTransform Constrained=Component(Wrist);
                if(!Goal.Equals(Constrained,1.e-5))
                {
                    const auto SetRotation=[&](int32 Bone,const FQuat& WorldInComponent)
                    {
                        const int32 Parent=Ref.GetParentIndex(Bone);
                        const FQuat ParentRotation=Parent==INDEX_NONE?FQuat::Identity:Component(Parent).GetRotation();
                        Mesh->BoneSpaceTransforms[Bone].SetRotation(
                            (ParentRotation.Inverse()*WorldInComponent).GetNormalized());
                        Mesh->MarkRefreshTransformDirty();
                        Mesh->RefreshBoneTransforms();
                    };
                    const FTransform Pivot=Component(Shoulder);
                    const FVector From=(Constrained.GetLocation()-Pivot.GetLocation()).GetSafeNormal();
                    const FVector To=(Goal.GetLocation()-Pivot.GetLocation()).GetSafeNormal();
                    if(!From.IsNearlyZero()&&!To.IsNearlyZero())
                    {
                        SetRotation(Shoulder,FQuat::FindBetweenNormals(From,To)*Pivot.GetRotation());
                        SetRotation(Wrist,Goal.GetRotation());
                    }
                }
            };
            if(bNavigation&&Previous.Num()!=Ref.GetNum())
            {
                ConstrainNavigationArm();
                if(!RefreshHandSurfaceVertices(Mesh,true))continue;
            }
            if(Shoulder!=INDEX_NONE&&Wrist!=INDEX_NONE&&Previous.Num()==Ref.GetNum())
            {
                TArray<int32> Bones;
                for(int32 Bone=Wrist;Bone!=INDEX_NONE;Bone=Ref.GetParentIndex(Bone))
                {
                    Bones.Add(Bone);
                    if(Bone==Shoulder)break;
                }
                if(Bones.Last()==Shoulder)
                {
                    for(int32 Bone=Wrist+1;Bone<Ref.GetNum();++Bone)
                        if(Ref.BoneIsChildOf(Bone,Wrist))Bones.Add(Bone);
                    TArray<FQuat> Current;
                    for(const int32 Bone:Bones)Current.Add(Mesh->BoneSpaceTransforms[Bone].GetRotation());
                    const FTransform RawWrist=WristInObject();
                    const FTransform History=Hand.DisplayedWristInObject.Get(RawWrist);
                    const FVector Travel=(RawWrist.GetLocation()-History.GetLocation())*Blend;
                    const FVector Preferred=History.GetLocation()+Travel.GetClampedToMaxSize(55.*DeltaSeconds);
                    const FQuat PreferredRotation=FQuat::Slerp(History.GetRotation(),RawWrist.GetRotation(),Blend).GetNormalized();
                    double InitialGap;
                    const int32 InitialNear=NearPalm(InitialGap);
                    const double Load=FMath::SmoothStep(.5,.99,Grip);
                    const FHandContactState RawHand=Hand;
                    FHandContactState BestHand=Hand;
                    TArray<FQuat> BestPose=Current;
                    double BestDepth=DBL_MAX,BestCost=DBL_MAX;
                    const auto Consider=[&]()
                    {
                        ConstrainNavigationArm();
                        if(!RefreshHandSurfaceVertices(Mesh,true))return;
                        const double Penetration=FMath::Max(0.,Depth()-.1);
                        const auto Actual=WristInObject();
                        double Separation;
                        const int32 Near=NearPalm(Separation);
                        const double Loss=FMath::Max(0,FMath::Max(3,InitialNear-1)-Near);
                        // Smoothing must not favor a detached hand just because
                        // it was already detached on the preceding frame.
                        const double Air=Separation==DBL_MAX?Half.Size():FMath::Max(0.,Separation-.18);
                        const double Cost=(Actual.GetLocation()-Preferred).Size()
                            +2.*Actual.GetRotation().AngularDistance(PreferredRotation)
                            +Load*(3.*Air+.25*Loss);
                        if(Penetration>BestDepth+1.e-4||
                            (FMath::Abs(Penetration-BestDepth)<=1.e-4&&Cost>=BestCost))return;
                        BestDepth=Penetration;
                        BestCost=Cost;
                        BestHand=Hand;
                        for(int32 I=0;I<Bones.Num();++I)BestPose[I]=Mesh->BoneSpaceTransforms[Bones[I]].GetRotation();
                    };
                    const auto SetPose=[&](const TArray<FQuat>& Pose)
                    {
                        for(int32 I=0;I<Bones.Num();++I)Mesh->BoneSpaceTransforms[Bones[I]].SetRotation(Pose[I]);
                        Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
                    };
                    // Keep the relative material location steady through turns.
                    // Check real skinned geometry for every candidate, giving
                    // clearance priority over closeness to the filtered goal.
                    Consider();
                    for(const double Follow:{Blend,(1.+Blend)*.5,.85,1.})
                    {
                        for(int32 I=0;I<Bones.Num();++I)
                        {
                            const int32 Bone=Bones[I];
                            FQuat Filtered=FQuat::Slerp(Previous[Bone].GetRotation(),Current[I],Follow).GetNormalized();
                            // The authored finger pose also moves between frames.
                            // Project the filtered pose back into its current cone.
                            if(Bone>Wrist&&GroundedAuthoredLocalPose[Track].IsValidIndex(Bone))
                            {
                                const FQuat Reference=GroundedAuthoredLocalPose[Track][Bone].GetRotation();
                                const double Angle=Reference.AngularDistance(Filtered);
                                const double Limit=FMath::DegreesToRadians(48.);
                                if(Angle>Limit)Filtered=FQuat::Slerp(Reference,Filtered,Limit/Angle).GetNormalized();
                            }
                            Mesh->BoneSpaceTransforms[Bone].SetRotation(Filtered);
                        }
                        Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
                        Consider();
                        if(BestDepth<=1.e-4&&BestCost<.4)break;
                    }
                    if(Grip>=.25&&BestCost>.4)
                    {
                        const FVector Zero=FVector::ZeroVector;
                        const auto SolveWrist=[&](const FVector& Local,const FQuat& LocalRotation)
                        {
                            const FQuat Rotation=(Object.GetRotation()*LocalRotation).GetNormalized();
                            const FVector Desired=Object.TransformPosition(Local);
                            double ErrorCm=0.,Alpha=0.;
                            FVector Residual,Anchor,Lever;
                            ApplyTaskObjectHandIK(Mesh,AuthoredObject,Center,Half,bLeft,ErrorCm,Alpha,
                                Residual,Anchor,Lever,&Desired,&Zero,1.,false,false,nullptr,0.,0.,&Rotation);
                            Consider();
                        };
                        SetPose(BestPose);
                        Hand=RawHand;
                        SolveWrist(Preferred,PreferredRotation);
                        if(BestDepth>1.e-4&&Face!=INDEX_NONE)
                        {
                            // If the local joint blend still intersects, allow
                            // space along the original contact normal.
                            const double Retreat=FMath::Min(4.,.2+BestDepth);
                            FVector Local=Preferred;
                            Local[Face]+=Hand.PalmFaceSign*Retreat;
                            SetPose(BestPose);
                            Hand=RawHand;
                            SolveWrist(Local,PreferredRotation);
                        }
                        if(Load>0.&&Face!=INDEX_NONE)
                        {
                            SetPose(BestPose);
                            Hand=BestHand;
                            double Separation=DBL_MAX;
                            if(RefreshHandSurfaceVertices(Mesh,true))NearPalm(Separation);
                            if(Separation!=DBL_MAX&&Separation>.25)
                            {
                                const FTransform From=WristInObject();
                                const double Advance=Load*FMath::Min(Separation-.16,55.*DeltaSeconds);
                                for(double Fraction : {1.,.5})
                                {
                                    FVector Goal=From.GetLocation();
                                    Goal[Face]-=BestHand.PalmFaceSign*Advance*Fraction;
                                    SetPose(BestPose);
                                    Hand=BestHand;
                                    SolveWrist(Goal,From.GetRotation());
                                    if(BestDepth<=1.e-4&&BestCost<.4)break;
                                }
                            }
                        }
                    }
                    SetPose(BestPose);
                    Hand=BestHand;
                    RefreshHandSurfaceVertices(Mesh,true);
                    if(bNavigation && Load>0. && Face!=INDEX_NONE
                        && Hand.bHasSurfaceVertex && Hand.bHasObjectAnchor)
                    {
                        // The elbow limit and final finger pose can change the
                        // rendered contact. Keep the same material and object
                        // anchor. Test small wrist corrections in the object
                        // frame without moving the support chain or the prop.
                        const FHandContactState Baseline=Hand;
                        const TArray<FQuat> StartPose=BestPose;
                        const FTransform Start=WristInObject();
                        const FVector Anchor=Object.TransformPosition(Baseline.ObjectAnchorLocal);
                        FVector Actual;
                        if(GetHandSurfaceVertexActorPosition(Mesh,Baseline.SurfaceVertexIndex,Actual))
                        {
                            const FVector LocalResidual=Object.InverseTransformVector(Anchor-Actual);
                            FVector Tangent=LocalResidual;
                            Tangent[Face]=0.;
                            double Remaining=(Anchor-Actual).Size();
                            double Air;
                            const int32 Near=NearPalm(Air);
                            const double BaseDepth=Depth();
                            const double DistanceBudget=FMath::Max(55.*DeltaSeconds,
                                (Start.GetLocation()-History.GetLocation()).Size());
                            const double AngleBudget=FMath::Max(FMath::DegreesToRadians(300.*DeltaSeconds),
                                Start.GetRotation().AngularDistance(History.GetRotation()));
                            const FVector Zero=FVector::ZeroVector;
                            const FQuat Rotation=(Object.GetRotation()*Start.GetRotation()).GetNormalized();
                            for(const FVector& Step:{Tangent,LocalResidual})
                            {
                                if(Step.IsNearlyZero())continue;
                                for(const double Fraction:{1.,.5})
                                {
                                    const FVector Local=Start.GetLocation()+
                                        Step.GetClampedToMaxSize(32.*DeltaSeconds)*Load*Fraction;
                                    const FVector Goal=Object.TransformPosition(Local);
                                    SetPose(StartPose);
                                    Hand=Baseline;
                                    double ErrorCm=0.,Alpha=0.;
                                    FVector Residual,Desired,Lever;
                                    if(!ApplyTaskObjectHandIK(Mesh,AuthoredObject,Center,Half,bLeft,ErrorCm,Alpha,
                                        Residual,Desired,Lever,&Goal,&Zero,1.,false,false,nullptr,0.,0.,&Rotation))continue;
                                    ConstrainNavigationArm();
                                    if(!RefreshHandSurfaceVertices(Mesh,true)
                                        ||!GetHandSurfaceVertexActorPosition(Mesh,Baseline.SurfaceVertexIndex,Actual))continue;
                                    const double Miss=(Anchor-Actual).Size();
                                    if(Miss>=Remaining-1.e-4)continue;
                                    const FTransform Tip=WristInObject();
                                    double Gap;
                                    if((Tip.GetLocation()-History.GetLocation()).Size()>DistanceBudget+1.e-4
                                        ||Tip.GetRotation().AngularDistance(History.GetRotation())>AngleBudget+1.e-5
                                        ||Depth()>BaseDepth+1.e-4 || NearPalm(Gap)<Near
                                        ||Gap>FMath::Max(.18,Air)+1.e-4)continue;
                                    Remaining=Miss;
                                    for(int32 I=0;I<Bones.Num();++I)
                                        BestPose[I]=Mesh->BoneSpaceTransforms[Bones[I]].GetRotation();
                                }
                            }
                            SetPose(BestPose);
                            Hand=Baseline;
                            RefreshHandSurfaceVertices(Mesh,true);
                        }
                    }
                }
            }
            if(Wrist!=INDEX_NONE)Hand.DisplayedWristInObject=WristInObject();
            if(Face!=INDEX_NONE&&!PalmVertices.IsEmpty())
            {
                FVector Sum=FVector::ZeroVector;
                int32 Count=0;
                for(const int32 Vertex:PalmVertices)
                {
                    FVector P;
                    if(GetHandSurfaceVertexActorPosition(Mesh,Vertex,P))
                    { Sum+=Object.InverseTransformPosition(P)-Center;++Count; }
                }
                if(Count>0)Hand.DisplayedPalmInObject=Sum/Count;
            }
        }
        Previous=Mesh->BoneSpaceTransforms;
        // Navigation must publish the mounts on the displayed skeleton,
        // including corrections on frames with no root displacement.
        if(bNavigation)UpdateCameraMounts(CurrentSampleA,CurrentSampleB,CurrentBlendAlpha);
    }
    return GetReplayStatus();
}

void AG1ReplayActor::AppendGroundedPalmContactStatus(const TSharedRef<FJsonObject>& Json)const
{
    if(!bGroundedObjectInteraction&&!bPreserveTaskAuthoredPose)return;
    Json->SetStringField(TEXT("ground_palm_contact_mode"),bPreserveTaskAuthoredPose
        ?TEXT("authored_animation_v1"):TEXT("task_surface_patch_v2"));
    if(GripTracks[0].bTorsoAuthoredValid)
    {
        const FQuat Actual=SourceSkeletalMesh->BoneSpaceTransforms[
            SourceSkeletalMesh->GetBoneIndex(PalmLandmark(SourceSkeletalMesh,TEXT("reach_torso")))].GetRotation();
        const FQuat Correction=(Actual*GripTracks[0].TorsoAuthoredLocalRotation.Inverse()).GetNormalized();
        Json->SetNumberField(TEXT("source_palm_torso_correction_degrees"),
            FMath::RadiansToDegrees(Correction.GetAngle()));
        Json->SetNumberField(TEXT("source_palm_torso_step_degrees"),
            FMath::RadiansToDegrees(Correction.AngularDistance(GripTracks[0].PreviousTorsoCorrection)));
    }
    for(const bool bSource:{true,false})
    {
        UPoseableMeshComponent* Mesh=bSource?SourceSkeletalMesh:TargetSkeletalMesh;
        if(!Mesh->IsVisible())continue;
        const TArray<FTransform>& AuthoredPose=GroundedAuthoredLocalPose[bSource?0:1];
        if(bPreserveTaskAuthoredPose&&AuthoredPose.Num()==Mesh->BoneSpaceTransforms.Num())
        {
            const FReferenceSkeleton& Ref=CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
            const int32 UpperRoot=Mesh->GetBoneIndex(PalmLandmark(Mesh,TEXT("reach_torso")));
            TArray<TSharedPtr<FJsonValue>> Names,Expected,Actual;
            double MaximumTranslation=0.0,MaximumScale=0.0;
            for(int32 Bone=0;Bone<AuthoredPose.Num();++Bone)
            {
                bool bUpper=false;
                for(int32 Ancestor=Bone;Ancestor!=INDEX_NONE;Ancestor=Ref.GetParentIndex(Ancestor))
                    if(Ancestor==UpperRoot){bUpper=true;break;}
                if(!bUpper)continue;
                Names.Add(MakeShared<FJsonValueString>(Ref.GetBoneName(Bone).ToString()));
                for(const bool bReference:{true,false})
                {
                    const FQuat Q=(bReference?AuthoredPose[Bone]:Mesh->BoneSpaceTransforms[Bone]).GetRotation().GetNormalized();
                    TArray<TSharedPtr<FJsonValue>> Values;
                    for(double Value:{Q.X,Q.Y,Q.Z,Q.W})Values.Add(MakeShared<FJsonValueNumber>(Value));
                    (bReference?Expected:Actual).Add(MakeShared<FJsonValueArray>(Values));
                }
                const FTransform Parent=Mesh->GetSocketTransform(
                    Ref.GetBoneName(Ref.GetParentIndex(Bone)),RTS_World);
                MaximumTranslation=FMath::Max(MaximumTranslation,Parent.TransformVector(
                    Mesh->BoneSpaceTransforms[Bone].GetTranslation()-AuthoredPose[Bone].GetTranslation()).Size());
                MaximumScale=FMath::Max(MaximumScale,
                    (Mesh->BoneSpaceTransforms[Bone].GetScale3D()-AuthoredPose[Bone].GetScale3D()).Size());
            }
            TSharedRef<FJsonObject> Audit=MakeShared<FJsonObject>();
            Audit->SetStringField(TEXT("reference"),TEXT("sampled_animation_before_task_adaptation"));
            Audit->SetArrayField(TEXT("bone_names"),Names);
            Audit->SetArrayField(TEXT("expected_local_quaternions_xyzw"),Expected);
            Audit->SetArrayField(TEXT("actual_local_quaternions_xyzw"),Actual);
            Audit->SetNumberField(TEXT("maximum_translation_error_cm"),MaximumTranslation);
            Audit->SetNumberField(TEXT("maximum_scale_error"),MaximumScale);
            Json->SetObjectField(FString(bSource?TEXT("source_"):TEXT("target_"))
                +TEXT("authored_upper_body_audit"),Audit);
        }
        if(AuthoredPose.Num()==Mesh->BoneSpaceTransforms.Num())
        {
            double MaxOffsetChange=0.0,MaxScaleChange=0.0,RootOffsetChange=0.0;
            FString OffsetBone;
            const FReferenceSkeleton& Ref=CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
            for(int32 Bone=1;Bone<AuthoredPose.Num();++Bone)
            {
                const FTransform Parent=Mesh->GetSocketTransform(
                    Ref.GetBoneName(Ref.GetParentIndex(Bone)),RTS_World);
                const FTransform& Actual=Mesh->BoneSpaceTransforms[Bone];
                const double OffsetChange=Parent.TransformVector(
                    Actual.GetTranslation()-AuthoredPose[Bone].GetTranslation()).Size();
                const FString ParentName=Ref.GetBoneName(Ref.GetParentIndex(Bone)).ToString();
                if(ParentName.Contains(TEXT("Armature"))
                    ||ParentName.Equals(TEXT("root"),ESearchCase::IgnoreCase))
                {
                    // Pelvis relative to an imported virtual armature carries
                    // root motion/grounding; it is not an anatomical segment.
                    RootOffsetChange=FMath::Max(RootOffsetChange,OffsetChange);
                    continue;
                }
                if(OffsetChange>MaxOffsetChange)
                {
                    MaxOffsetChange=OffsetChange;
                    OffsetBone=Ref.GetBoneName(Bone).ToString();
                }
                MaxScaleChange=FMath::Max(MaxScaleChange,
                    (Actual.GetScale3D()-AuthoredPose[Bone].GetScale3D()).Size());
            }
            const FString Prefix=bSource?TEXT("source_"):TEXT("target_");
            Json->SetNumberField(Prefix+TEXT("anatomical_offset_change_cm"),MaxOffsetChange);
            Json->SetStringField(Prefix+TEXT("anatomical_offset_worst_bone"),OffsetBone);
            Json->SetNumberField(Prefix+TEXT("anatomical_scale_change"),MaxScaleChange);
            Json->SetNumberField(Prefix+TEXT("structural_root_offset_change_cm"),RootOffsetChange);
        }
        const int32 ObjectIndex=ObjectRoles.IndexOfByKey(
            bSource?TEXT("source_object"):TEXT("target_object"));
        if(ObjectParts.IsValidIndex(ObjectIndex)&&AuthoredPose.Num()==Mesh->BoneSpaceTransforms.Num())
        {
            const FQuat ObjectRotation=ObjectParts[ObjectIndex]->GetComponentTransform()
                .GetRelativeTransform(GetActorTransform()).GetRotation();
            const FReferenceSkeleton& Ref=CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset())->GetRefSkeleton();
            for(const bool bLeft:{true,false})
            {
                const FName Wrist=PalmLandmark(Mesh,HumanoidRig::SidedRole(bLeft,TEXT("wrist")));
                const int32 WristIndex=Mesh->GetBoneIndex(Wrist);
                if(WristIndex==INDEX_NONE)continue;
                const FQuat Expected=GetGroundedWristRotation(Mesh,bLeft,ObjectRotation);
                const FQuat Actual=Mesh->GetSocketTransform(Wrist,RTS_Actor).GetRotation();
                double FingerError=0.0;
                for(int32 Bone=0;Bone<AuthoredPose.Num();++Bone)
                    for(int32 Parent=Ref.GetParentIndex(Bone);Parent!=INDEX_NONE;Parent=Ref.GetParentIndex(Parent))
                        if(Parent==WristIndex)
                        {
                            FingerError=FMath::Max(FingerError,FMath::RadiansToDegrees(
                                AuthoredPose[Bone].GetRotation().AngularDistance(
                                    Mesh->BoneSpaceTransforms[Bone].GetRotation())));
                            break;
                        }
                const FString Key=FString(bSource?TEXT("source_"):TEXT("target_"))
                    +(bLeft?TEXT("left_"):TEXT("right_"))+TEXT("authored_hand_");
                Json->SetNumberField(Key+TEXT("wrist_error_degrees"),
                    FMath::RadiansToDegrees(Expected.AngularDistance(Actual)));
                Json->SetNumberField(Key+TEXT("finger_error_degrees"),FingerError);
                for(const bool bExpected:{true,false})
                {
                    const FQuat Q=(GetActorTransform().GetRotation()
                        *(bExpected?Expected:Actual)).GetNormalized();
                    TArray<TSharedPtr<FJsonValue>> Values;
                    for(double V:{Q.X,Q.Y,Q.Z,Q.W})Values.Add(MakeShared<FJsonValueNumber>(V));
                    Json->SetArrayField(Key+(bExpected?TEXT("expected_xyzw"):TEXT("actual_xyzw")),Values);
                }
            }
        }
        const FHandSurfaceVertexCache& Cache=bSource?SourceHandSurfaceCache:TargetHandSurfaceCache;
        const FSkeletalMeshRenderData* Data=Mesh->GetSkeletalMeshRenderData();
        FSkinWeightVertexBuffer* Weights=Mesh->GetSkinWeightBuffer(0);
        if(!Data||Data->LODRenderData.IsEmpty()||!Weights)continue;
        TArray<FMatrix44f> Matrices;Mesh->CacheRefToLocalMatrices(Matrices);
        for(const bool bLeft:{true,false})
        {
            const FString Key=(bSource?TEXT("source_"):TEXT("target_"))
                +FString(bLeft?TEXT("left_palm_patch"):TEXT("right_palm_patch"));
            const TArray<int32>& Indices=bLeft?Cache.LeftPalmPatchIndices:Cache.RightPalmPatchIndices;
            TArray<FVector> Actual;
            TArray<TSharedPtr<FJsonValue>> Samples,Ids;
            for(const int32 Index:Indices)
            {
                const FVector World=Mesh->GetComponentTransform().TransformPosition(
                    FVector(USkinnedMeshComponent::GetSkinnedVertexPosition(
                        Mesh,Index,Data->LODRenderData[0],*Weights,Matrices)));
                Actual.Add(GetActorTransform().InverseTransformPosition(World));
                TArray<TSharedPtr<FJsonValue>> XYZ;
                for(double V:{World.X,World.Y,World.Z})XYZ.Add(MakeShared<FJsonValueNumber>(V));
                Samples.Add(MakeShared<FJsonValueArray>(XYZ));
                Ids.Add(MakeShared<FJsonValueNumber>(Index));
            }
            FPalmCoordinates Frame;
            FQuat Semantic;
            if(Actual.Num()<4||!SemanticPalmFrame(Mesh,bLeft,Semantic)||!PalmCoordinates(Mesh,bLeft,Semantic,Frame))continue;
            const FVector Normal=GetActorTransform().TransformVectorNoScale(PatchNormal(Actual,Frame));
            TArray<TSharedPtr<FJsonValue>> N;
            for(double V:{Normal.X,Normal.Y,Normal.Z})N.Add(MakeShared<FJsonValueNumber>(V));
            const FHandContactState& Hand=bSource
                ?(bLeft?GripTracks[0].LeftHandState:GripTracks[0].RightHandState)
                :(bLeft?GripTracks[1].LeftHandState:GripTracks[1].RightHandState);
            Json->SetArrayField(Key+TEXT("_vertices_world"),Samples);
            Json->SetArrayField(Key+TEXT("_vertex_indices"),Ids);
            Json->SetArrayField(Key+TEXT("_normal_world"),N);
            Json->SetNumberField(Key+TEXT("_face_axis"),Hand.PalmFaceAxis!=INDEX_NONE?Hand.PalmFaceAxis:Hand.FaceAxis);
            Json->SetNumberField(Key+TEXT("_face_sign"),Hand.PalmFaceAxis!=INDEX_NONE?Hand.PalmFaceSign:Hand.FaceSign);
        }
    }
}
