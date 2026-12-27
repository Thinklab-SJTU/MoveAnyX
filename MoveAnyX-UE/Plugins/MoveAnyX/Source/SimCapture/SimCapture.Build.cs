// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
using System.IO;
using UnrealBuildTool;

public class SimCapture : ModuleRules
{
	public SimCapture(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        PublicIncludePaths.AddRange(new string[]
        {
            Path.Combine(ModuleDirectory, "Public"),
            Path.Combine(ModuleDirectory, "Public", "Animation"),
            Path.Combine(ModuleDirectory, "Public", "Interaction"),
            Path.Combine(ModuleDirectory, "Public", "Sensors"),
            Path.Combine(ModuleDirectory, "Public", "World"),
        });

        PrivateIncludePaths.AddRange(new string[]
        {
            Path.Combine(ModuleDirectory, "Private"),
            Path.Combine(ModuleDirectory, "Private", "Animation"),
            Path.Combine(ModuleDirectory, "Private", "Interaction"),
            Path.Combine(ModuleDirectory, "Private", "Sensors"),
            Path.Combine(ModuleDirectory, "Private", "Tests"),
            Path.Combine(ModuleDirectory, "Private", "World"),
        });

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core",
			"CoreUObject",
			"Engine",
			"RenderCore",
			"RHI",
			"ImageCore",
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"Projects",
			"ImageWrapper",
			"Json",
			"JsonUtilities",
			// For dynamic AnimMontage (CreateSlotAnimationAsDynamicMontage)
			"AnimGraphRuntime",
			"AnimationCore",
			"PhysicsCore",
			"AIModule",
			"NavigationSystem",
			"ProceduralMeshComponent",
		});

		if (Target.bBuildEditor)
		{
			PrivateDependencyModuleNames.AddRange(new string[]
			{
				"PhysicsUtilities",
				"MeshUtilitiesEngine",
				"UnrealEd",
			});
		}
	}
}
