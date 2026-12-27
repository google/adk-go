// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package agentengine handles command line parameters and execution logic for agentengine deployment.
package agentengine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	aiplatform "cloud.google.com/go/aiplatform/apiv1beta1"
	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"github.com/spf13/cobra"
	"google.golang.org/api/option"
	"google.golang.org/protobuf/types/known/durationpb"
	"google.golang.org/protobuf/types/known/fieldmaskpb"
	"google.golang.org/protobuf/types/known/structpb"

	"google.golang.org/adk/v2/cmd/adkgo/internal/deploy"
	"google.golang.org/adk/v2/internal/cli/util"
	"google.golang.org/adk/v2/server/agentengine"
)

// agentEngineOperationTimeout bounds how long we wait for a
// CreateReasoningEngine/UpdateReasoningEngine long-running operation to
// complete. Building and deploying the container image typically takes
// 15-30 minutes, well over the client's default per-RPC timeout, even on a
// successful deployment.
const agentEngineOperationTimeout = 45 * time.Minute

type gCloudFlags struct {
	region      string
	projectName string
}

type memoryBankFlags struct {
	deploy bool
	model  string
	ttl    time.Duration
}

type agentEngineServiceFlags struct {
	name          string
	displayName   string
	serverPort    int
	agentEngineID string
	memoryBank    memoryBankFlags
	env           []string
	defaultEnv    bool
	envVars       []*aiplatformpb.EnvVar
	updateEnv     bool
	secrets       []string
	secretEnv     []*aiplatformpb.SecretEnvVar
}

type buildFlags struct {
	tempDir             string
	execPath            string
	execFile            string
	dockerfileBuildPath string
	archivePath         string
}

type sourceFlags struct {
	srcBasePath        string
	entryPointPath     string
	origEntryPointPath string
	sourceDir          string
}

type deployAgentEngineFlags struct {
	gcloud      gCloudFlags
	agentEngine agentEngineServiceFlags
	build       buildFlags
	source      sourceFlags
}

var flags deployAgentEngineFlags

// agentEngineCmd represents the agentEngine command
var agentEngineCmd = &cobra.Command{
	Use:   "agentengine",
	Short: "Deploys the application to Agent Engine.",
	Long:  `Deploys the application to Agent Engine. It creates a source archive, uploads it to create a Reasoning Engine, and cleans up temporary files.`,
	Args:  cobra.ExactArgs(0),
	RunE: func(cmd *cobra.Command, args []string) error {
		flags.agentEngine.updateEnv = cmd.Flags().Changed("env") || cmd.Flags().Changed("default_env")
		return flags.deployOnAgentEngine()
	},
}

// init creates flags and adds subcommand to parent
func init() {
	deploy.DeployCmd.AddCommand(agentEngineCmd)

	agentEngineCmd.PersistentFlags().StringVarP(&flags.gcloud.region, "region", "r", "", "GCP Region")
	agentEngineCmd.PersistentFlags().StringVarP(&flags.gcloud.projectName, "project_name", "p", "", "GCP Project Name")
	agentEngineCmd.PersistentFlags().StringVarP(&flags.agentEngine.name, "name", "s", "", "Agent Engine name")
	agentEngineCmd.PersistentFlags().StringVarP(&flags.build.tempDir, "temp_dir", "t", "", "Temp dir for build, defaults to os.TempDir() if not specified")
	agentEngineCmd.PersistentFlags().IntVar(&flags.agentEngine.serverPort, "server_port", 8080, "agentEngine server port")
	agentEngineCmd.PersistentFlags().StringVarP(&flags.source.entryPointPath, "entry_point_path", "e", "", "Path to an entry point (go 'main')")
	agentEngineCmd.PersistentFlags().StringVarP(&flags.source.sourceDir, "source_dir", "d", "", "Directory to archive, defaults to current working directory")
	agentEngineCmd.PersistentFlags().StringVar(&flags.agentEngine.agentEngineID, "agent_engine_id", "", "ID of the Agent Engine instance to update if it exists (default: \"\", which means a new instance will be created).")
	agentEngineCmd.PersistentFlags().BoolVar(&flags.agentEngine.memoryBank.deploy, "mem_deploy", false, "If set to true then memory bank will be deployed too")
	agentEngineCmd.PersistentFlags().StringVar(&flags.agentEngine.memoryBank.model, "mem_model", "", "Name of the model to be used for memory generation, as publishers/google/models/<model_id>. If empty, Memory Bank uses its own default model."+
		" A non-empty value is prefixed with projects/<project_name>/locations/<region>, so the model must be available in that region. To list models, GET"+
		" https://${LOCATION_ID}-aiplatform.googleapis.com/v1beta1/publishers/google/models")
	agentEngineCmd.PersistentFlags().DurationVar(&flags.agentEngine.memoryBank.ttl, "mem_ttl", time.Hour*24*365, "Time-To-Live for memories")
	agentEngineCmd.PersistentFlags().StringArrayVar(&flags.agentEngine.secrets, "secret", nil, "Secret Manager secret to expose as an environment variable, as ENV_VARIABLE=SECRET:VERSION, where SECRET is a bare secret name (not a resource path) and VERSION is a version number, \"latest\" or a Secret Manager alias. The Reasoning Engine Service Agent needs roles/secretmanager.secretAccessor on the secret, or the deployed agent cannot read it. Not supported with --agent_engine_id. Can be repeated.")
	registerEnvironmentFlags(agentEngineCmd, &flags.agentEngine)
}

var secretFlagRegexp = regexp.MustCompile(`^([^=]+)=([A-Za-z0-9_-]+):([A-Za-z0-9_-]+)$`)

// parseSecrets converts ENV_VARIABLE=SECRET:VERSION values into SecretEnvVars.
// Names already used by env are rejected, since a variable cannot be both.
func parseSecrets(specs []string, env []*aiplatformpb.EnvVar) ([]*aiplatformpb.SecretEnvVar, error) {
	var out []*aiplatformpb.SecretEnvVar
	seen := map[string]bool{}
	for _, e := range env {
		seen[e.Name] = true
	}
	for i, spec := range specs {
		m := secretFlagRegexp.FindStringSubmatch(spec)
		if m == nil {
			return nil, fmt.Errorf("invalid --secret value at position %d, want ENV_VARIABLE=SECRET:VERSION", i+1)
		}
		if !environmentNamePattern.MatchString(m[1]) {
			return nil, fmt.Errorf("invalid --secret value at position %d: environment variable name must match %s", i+1, environmentNamePattern)
		}
		if seen[m[1]] {
			return nil, fmt.Errorf("invalid --secret value at position %d: environment variable name is already set by --env, a default or another --secret", i+1)
		}
		seen[m[1]] = true
		out = append(out, &aiplatformpb.SecretEnvVar{
			Name:      m[1],
			SecretRef: &aiplatformpb.SecretRef{Secret: m[2], Version: m[3]},
		})
	}
	return out, nil
}

// computeFlags uses command line arguments to create a full config
func (f *deployAgentEngineFlags) computeFlags() error {
	return util.LogStartStop("Computing flags & preparing temp",
		func(p util.Printer) error {
			env, err := f.environmentVariables()
			if err != nil {
				return err
			}
			f.agentEngine.envVars = env
			secretEnv, err := parseSecrets(f.agentEngine.secrets, env)
			if err != nil {
				return err
			}
			if len(secretEnv) > 0 && f.agentEngine.agentEngineID != "" {
				return errors.New("--secret is not supported with --agent_engine_id: this command cannot set secrets when updating an existing Agent Engine")
			}
			f.agentEngine.secretEnv = secretEnv
			// The flag value as typed, for the rejection message below: the user
			// has to be able to find it in their own command line.
			typedEntryPointPath := f.source.entryPointPath
			// origEntryPointPath is written into a RUN line that runs on Linux,
			// so a Windows path has to reach it with forward slashes.
			f.source.origEntryPointPath = filepath.ToSlash(f.source.entryPointPath)
			absp, err := filepath.Abs(f.source.entryPointPath)
			if err != nil {
				return fmt.Errorf("cannot make an absolute path from '%v': %w", f.source.entryPointPath, err)
			}
			f.source.entryPointPath = absp

			// come up with a executable name based on entry point path.
			// Deriving and checking it happens before the temp dir is created:
			// everything here can fail, and cleanTemp only runs after a fully
			// successful deploy, so a rejected value would otherwise leave an
			// empty agentEngine_<timestamp>_* directory behind. Nothing above
			// needs the directory; every field that resolves against it
			// (execPath, dockerfileBuildPath, archivePath) is assigned below.
			dir, file := filepath.Split(f.source.entryPointPath)
			f.source.srcBasePath = dir
			f.source.entryPointPath = file
			if f.build.execPath == "" {
				exec, err := util.StripExtension(f.source.entryPointPath, ".go")
				if err != nil {
					return fmt.Errorf("cannot strip '.go' extension from entry point path '%v': %w", f.source.entryPointPath, err)
				}
				f.build.execFile = exec
			}

			// Both values are embedded in a Dockerfile RUN (shell-form)
			// instruction, so they need the stricter shell-safe allowlist,
			// not just the quote/newline blocklist used where a value only
			// reaches a non-shell-form context (COPY path, CMD exec array).
			if err := util.ValidateShellArgSafe(f.build.execFile,
				fmt.Sprintf("executable name derived from --entry_point_path %q:", typedEntryPointPath)); err != nil {
				return err
			}
			if err := util.ValidateShellArgSafe(f.source.origEntryPointPath, "--entry_point_path"); err != nil {
				return err
			}

			if f.build.tempDir == "" {
				f.build.tempDir = os.TempDir()
			}
			absp, err = filepath.Abs(f.build.tempDir)
			if err != nil {
				return fmt.Errorf("cannot make an absolute path from '%v': %w", f.build.tempDir, err)
			}
			f.build.tempDir, err = os.MkdirTemp(absp, "agentEngine_"+time.Now().Format("20060102_150405__")+"*")
			if err != nil {
				return fmt.Errorf("cannot create a temporary sub directory in '%v': %w", absp, err)
			}
			p("Using temp dir:", f.build.tempDir)

			if f.build.execPath == "" {
				f.build.execPath = path.Join(f.build.tempDir, f.build.execFile)
			}
			f.build.dockerfileBuildPath = path.Join(f.build.tempDir, "Dockerfile")
			f.build.archivePath = path.Join(f.build.tempDir, "archive.tgz")

			dateTimeString := time.Now().Format(time.RFC3339)
			f.agentEngine.displayName = f.agentEngine.name
			if f.agentEngine.displayName == "" {
				f.agentEngine.displayName = "ADK Agent: " + dateTimeString
			}

			// prefix an explicit model with the project and region
			if f.agentEngine.memoryBank.model != "" {
				f.agentEngine.memoryBank.model = fmt.Sprintf("projects/%s/locations/%s/%s", f.gcloud.projectName, f.gcloud.region, f.agentEngine.memoryBank.model)
			}

			return nil
		})
}

func (f *deployAgentEngineFlags) cleanTemp() error {
	return util.LogStartStop("Cleaning temp",
		func(p util.Printer) error {
			p("Clean temp starting with", f.build.tempDir)
			err := os.RemoveAll(f.build.tempDir)
			if err != nil {
				return fmt.Errorf("failed to clean temp directory %v: %w", f.build.tempDir, err)
			}
			return nil
		})
}

// defaultBuilderGoVersion is a last-resort builder image tag, used only when the
// application's go.mod cannot be read and the running toolchain version cannot
// be determined. It is a rolling tag rather than a pinned version: since this
// branch is reached only when the required toolchain is entirely unknown, a
// pinned default would re-rot exactly like the hardcoded tag this change removes,
// whereas "latest" can never be too old for the app. GOTOOLCHAIN=auto in the
// builder stage still downgrades in-image if the module needs an older toolchain.
const defaultBuilderGoVersion = "latest"

// builderGoVersion returns the Go version tag for the builder image. It prefers
// the go directive declared in the application's go.mod so the managed build
// uses a toolchain that satisfies what the app requires, falling back to the
// version of the toolchain running adkgo, then to defaultBuilderGoVersion.
func builderGoVersion(sourceDir string) string {
	dir := sourceDir
	if dir == "" {
		if wd, err := os.Getwd(); err == nil {
			dir = wd
		}
	}
	if data, err := os.ReadFile(filepath.Join(dir, "go.mod")); err == nil {
		if v := goVersionFromModFile(data); v != "" {
			return v
		}
	}
	if v := strings.TrimPrefix(runtime.Version(), "go"); isGoVersion(v) {
		return v
	}
	return defaultBuilderGoVersion
}

// goVersionFromModFile extracts the value of the top-level `go` directive
// (e.g. "1.26.5") from go.mod contents, or "" if it is absent or malformed.
func goVersionFromModFile(data []byte) string {
	for line := range strings.SplitSeq(string(data), "\n") {
		rest, ok := strings.CutPrefix(strings.TrimSpace(line), "go ")
		if !ok {
			continue
		}
		// Drop a trailing line comment (e.g. `go 1.26.5 // pinned`) so it does
		// not leak into the FROM instruction and break the Dockerfile.
		if i := strings.Index(rest, "//"); i >= 0 {
			rest = rest[:i]
		}
		if v := strings.TrimSpace(rest); isGoVersion(v) {
			return v
		}
	}
	return ""
}

// goVersionPattern matches a Go version number such as "1", "1.26", "1.26.5",
// or "1.26rc1". Validating the whole shape (not just the leading digit) guards
// against matching a module path inside a require block and against carrying a
// malformed value like "1abc" into a "golang:1abc" tag that does not exist.
var goVersionPattern = regexp.MustCompile(`^[0-9]+(\.[0-9]+){0,2}([a-z]+[0-9]+)?$`)

// isGoVersion reports whether s looks like a Go version number.
func isGoVersion(s string) bool {
	return goVersionPattern.MatchString(s)
}

// prepareDockerfile creates a temporary Dockerfile which will be executed by agentEngine
func (f *deployAgentEngineFlags) prepareDockerfile() error {
	return util.LogStartStop("Preparing Dockerfile",
		func(p util.Printer) error {
			p("Writing:", f.build.dockerfileBuildPath)

			// Every value below is read off the receiver, not off the package
			// global. computeFlags validates the receiver, so a read of the
			// global here would let the guard and the line it guards come apart
			// for any caller that is not the cobra RunE.
			var b strings.Builder
			b.WriteString("\nFROM golang:" + builderGoVersion(f.source.sourceDir) + " AS builder\n")
			// GOTOOLCHAIN=auto lets the in-image go command fetch the toolchain
			// go.mod requires when the base tag is older than the module needs.
			// The official golang images pin GOTOOLCHAIN=local, so without this a
			// residual version mismatch (Docker Hub publishing lag, or a transitive
			// dependency requiring a newer toolchain) is fatal instead of recoverable.
			b.WriteString("ENV GOTOOLCHAIN=auto\n")
			b.WriteString(`WORKDIR /app
COPY . .
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags "-s -w" -o ` + f.build.execFile + ` ` + f.source.origEntryPointPath + `

FROM gcr.io/distroless/static-debian11

COPY --from=builder /app/` + f.build.execFile + `  /app/` + f.build.execFile + `
EXPOSE ` + strconv.Itoa(f.agentEngine.serverPort) + `
# Command to run the executable when the container starts
CMD ["/app/` + f.build.execFile + `", "web", "-host", "0.0.0.0", "-port", "` + strconv.Itoa(f.agentEngine.serverPort) + `"`)

			b.WriteString(`, "agentengine"`)

			b.WriteString(`]`)
			return os.WriteFile(f.build.dockerfileBuildPath, []byte(b.String()), 0o600)
		})
}

// createArchive creates a tar archive containing the source code and Dockerfile
func (f *deployAgentEngineFlags) createArchive() error {
	return util.LogStartStop("Creating source archive",
		func(p util.Printer) error {
			workspaceRoot := f.source.sourceDir
			if workspaceRoot == "" {
				var err error
				workspaceRoot, err = os.Getwd()
				if err != nil {
					return fmt.Errorf("cannot get current working directory: %w", err)
				}
			}
			p("Creating:", f.build.archivePath)
			workspaceRoot, err := filepath.Abs(workspaceRoot)
			if err != nil {
				return fmt.Errorf("cannot resolve source directory: %w", err)
			}
			// GNU tar reads "C:\..." as host:file, so run tar in the archive's
			// directory and pass only the file name.
			cmd := exec.Command("tar", "-czf", filepath.Base(f.build.archivePath),
				"-C", workspaceRoot, "--exclude=.git", "--exclude=adkgo", ".",
				"-C", f.build.tempDir, "Dockerfile")
			cmd.Dir = filepath.Dir(f.build.archivePath)
			return util.LogCommand(cmd, p)
		})
}

// memoryBankContextSpec returns the Memory Bank configuration that a deployment
// with --mem_deploy sends. When --mem_model is empty it leaves GenerationConfig
// unset, so Memory Bank picks the model and its endpoint, as it does for
// adk-python's deploy, rather than the CLI hardcoding a model that retires.
func (f *deployAgentEngineFlags) memoryBankContextSpec() *aiplatformpb.ReasoningEngineContextSpec {
	cfg := &aiplatformpb.ReasoningEngineContextSpec_MemoryBankConfig{
		TtlConfig: &aiplatformpb.ReasoningEngineContextSpec_MemoryBankConfig_TtlConfig{
			Ttl: &aiplatformpb.ReasoningEngineContextSpec_MemoryBankConfig_TtlConfig_DefaultTtl{
				DefaultTtl: durationpb.New(f.agentEngine.memoryBank.ttl),
			},
		},
	}
	if f.agentEngine.memoryBank.model != "" {
		cfg.GenerationConfig = &aiplatformpb.ReasoningEngineContextSpec_MemoryBankConfig_GenerationConfig{
			Model: f.agentEngine.memoryBank.model,
		}
	}
	return &aiplatformpb.ReasoningEngineContextSpec{MemoryBankConfig: cfg}
}

// createRequest builds the CreateReasoningEngine request, without the optional
// Memory Bank context.
func (f *deployAgentEngineFlags) createRequest(parent string, archiveContent []byte, methods []*structpb.Struct) *aiplatformpb.CreateReasoningEngineRequest {
	req := &aiplatformpb.CreateReasoningEngineRequest{
		Parent: parent,
		ReasoningEngine: &aiplatformpb.ReasoningEngine{
			DisplayName: f.agentEngine.displayName,
			Spec: &aiplatformpb.ReasoningEngineSpec{
				DeploymentSource: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_{
					SourceCodeSpec: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec{
						Source: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_InlineSource_{
							InlineSource: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_InlineSource{
								SourceArchive: archiveContent,
							},
						},
						LanguageSpec: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_ImageSpec_{
							ImageSpec: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_ImageSpec{},
						},
					},
				},
				AgentFramework: "google-adk",
				DeploymentSpec: &aiplatformpb.ReasoningEngineSpec_DeploymentSpec{
					Env:       f.agentEngine.envVars,
					SecretEnv: f.agentEngine.secretEnv,
				},
				ClassMethods: methods,
			},
		},
	}
	return req
}

// gcloudDeployToAgentEngine invokes gcloud to deploy source on agentEngine
func (f *deployAgentEngineFlags) gcloudDeployToAgentEngine(opts ...option.ClientOption) error {
	return util.LogStartStop("Deploying to Agent Engine",
		func(p util.Printer) error {
			ctx := context.Background()
			parent := fmt.Sprintf("projects/%s/locations/%s", f.gcloud.projectName, f.gcloud.region)
			endpoint := fmt.Sprintf("%s-aiplatform.googleapis.com:443", f.gcloud.region)
			opts = append([]option.ClientOption{option.WithEndpoint(endpoint)}, opts...)
			client, err := aiplatform.NewReasoningEngineClient(ctx, opts...)
			if err != nil {
				return fmt.Errorf("cannot create ReasoningEngineClient: %w", err)
			}
			defer func() {
				if err := client.Close(); err != nil {
					p("Warning: failed to close ReasoningEngineClient: %v", err)
				}
			}()

			archiveContent, err := os.ReadFile(f.build.archivePath)
			if err != nil {
				return fmt.Errorf("cannot read archive file: %w", err)
			}

			methods, err := agentengine.ListClassMethods()
			if err != nil {
				return fmt.Errorf("cannot list class methods: %w", err)
			}
			methodsJSON, err := json.Marshal(methods)
			if err != nil {
				return fmt.Errorf("cannot marshal methods: %w", err)
			}
			p("Methods:", string(methodsJSON))

			req := f.createRequest(parent, archiveContent, methods)

			if f.agentEngine.memoryBank.deploy {
				req.ReasoningEngine.ContextSpec = f.memoryBankContextSpec()
			}

			p("Sending CreateReasoningEngine request...")
			op, err := client.CreateReasoningEngine(ctx, req)
			if err != nil {
				return fmt.Errorf("CreateReasoningEngine failed: %w", err)
			}

			p("Waiting for operation to complete...")
			// Agent Engine deployments build and push a container image, which can
			// take well beyond the client's default per-RPC timeout even though the
			// deployment itself succeeds. Give the poll loop a long, explicit
			// deadline instead of letting it inherit the default.
			waitCtx, cancel := context.WithTimeout(ctx, agentEngineOperationTimeout)
			defer cancel()
			re, err := op.Wait(waitCtx)
			if err != nil {
				return fmt.Errorf("operation failed: %w", err)
			}

			p("Deployed Reasoning Engine:", re.Name)
			p("Display Name:", re.DisplayName)

			return nil
		})
}

// gcloudUpdateAgentEngine invokes gcloud to update source on agentEngine
func (f *deployAgentEngineFlags) gcloudUpdateAgentEngine(opts ...option.ClientOption) error {
	return util.LogStartStop("Updating Agent Engine",
		func(p util.Printer) error {
			ctx := context.Background()
			name := fmt.Sprintf("projects/%s/locations/%s/reasoningEngines/%s", f.gcloud.projectName, f.gcloud.region, f.agentEngine.agentEngineID)
			endpoint := fmt.Sprintf("%s-aiplatform.googleapis.com:443", f.gcloud.region)
			opts = append([]option.ClientOption{option.WithEndpoint(endpoint)}, opts...)
			client, err := aiplatform.NewReasoningEngineClient(ctx, opts...)
			if err != nil {
				return fmt.Errorf("cannot create ReasoningEngineClient: %w", err)
			}
			defer func() {
				if err := client.Close(); err != nil {
					p("Warning: failed to close ReasoningEngineClient: %v", err)
				}
			}()

			archiveContent, err := os.ReadFile(f.build.archivePath)
			if err != nil {
				return fmt.Errorf("cannot read archive file: %w", err)
			}

			methods, err := agentengine.ListClassMethods()
			if err != nil {
				return fmt.Errorf("cannot list class methods: %w", err)
			}
			methodsJSON, err := json.Marshal(methods)
			if err != nil {
				return fmt.Errorf("cannot marshal methods: %w", err)
			}
			p("Methods:", string(methodsJSON))

			req := &aiplatformpb.UpdateReasoningEngineRequest{
				ReasoningEngine: &aiplatformpb.ReasoningEngine{
					Name: name,
					Spec: &aiplatformpb.ReasoningEngineSpec{
						DeploymentSource: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_{
							SourceCodeSpec: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec{
								Source: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_InlineSource_{
									InlineSource: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_InlineSource{
										SourceArchive: archiveContent,
									},
								},
								LanguageSpec: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_ImageSpec_{
									ImageSpec: &aiplatformpb.ReasoningEngineSpec_SourceCodeSpec_ImageSpec{},
								},
							},
						},
						ClassMethods: methods,
					},
				},
				UpdateMask: &fieldmaskpb.FieldMask{Paths: []string{"spec.source_code_spec", "spec.class_methods"}},
			}

			if f.agentEngine.updateEnv {
				req.ReasoningEngine.Spec.DeploymentSpec = &aiplatformpb.ReasoningEngineSpec_DeploymentSpec{Env: f.agentEngine.envVars}
				req.UpdateMask.Paths = append(req.UpdateMask.Paths, "spec.deployment_spec.env")
			}

			if f.agentEngine.memoryBank.deploy {
				req.ReasoningEngine.ContextSpec = f.memoryBankContextSpec()
				req.UpdateMask.Paths = append(req.UpdateMask.Paths, "spec.context_spec")
			}

			p("Sending UpdateReasoningEngine request...")
			op, err := client.UpdateReasoningEngine(ctx, req)
			if err != nil {
				return fmt.Errorf("UpdateReasoningEngine failed: %w", err)
			}

			p("Waiting for operation to complete...")
			// See the matching comment in gcloudDeployToAgentEngine: the default
			// per-RPC timeout is shorter than a real deployment can take.
			waitCtx, cancel := context.WithTimeout(ctx, agentEngineOperationTimeout)
			defer cancel()
			re, err := op.Wait(waitCtx)
			if err != nil {
				return fmt.Errorf("operation failed: %w", err)
			}

			p("Updated Reasoning Engine:", re.Name)
			p("Display Name:", re.DisplayName)

			return nil
		})
}

// deployOnAgentEngine executes the sequence of actions preparing and deploying the agent to agentEngine
func (f *deployAgentEngineFlags) deployOnAgentEngine() error {
	err := f.computeFlags()
	if err != nil {
		return err
	}
	err = f.prepareDockerfile()
	if err != nil {
		return err
	}
	err = f.createArchive()
	if err != nil {
		return err
	}
	if f.agentEngine.agentEngineID != "" {
		err = f.gcloudUpdateAgentEngine()
	} else {
		err = f.gcloudDeployToAgentEngine()
	}
	if err != nil {
		return err
	}
	err = f.cleanTemp()
	if err != nil {
		return err
	}

	return nil
}
