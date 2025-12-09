DependenciesDir = "%{wks.location}/Thirdparty"

-- Store all your dependencies in a table.
Dependencies = {}

Dependencies["Spdlog"] = { -- spdlog is a header only library, so you don't need to link.
	PackageName = "Spdlog",
	IncludeDirectories = {
		"%{DependenciesDir}/spdlog/include",
	},
}