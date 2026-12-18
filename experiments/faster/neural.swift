// Runs the middle of the 2x upscaler on the Neural Engine for faster.py.
// One byte in, one prediction, one byte out. The numbers travel through shared memory.
import CoreML
import Foundation

func stop(_ text:String) -> Never {
    FileHandle.standardError.write((text+"\n").data(using:.utf8)!)
    exit(1)
}
let args = CommandLine.arguments
guard args.count == 3, let fd = Int32(args[2]) else { stop("Expected a model and a file number") }
let shape = [1,64,360,640], size = shape.reduce(1,*)*2
guard let memory = mmap(nil,size,PROT_READ | PROT_WRITE,MAP_SHARED,fd,0), memory != MAP_FAILED else { stop("No shared memory") }
do {
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    let model = try MLModel(contentsOf:URL(fileURLWithPath:args[1]),configuration:config)
    let strides = [64*360*640,360*640,640,1].map { NSNumber(value:$0) }
    let input = try MLMultiArray(dataPointer:memory,shape:shape.map { NSNumber(value:$0) },dataType:.float16,strides:strides)
    let features = try MLDictionaryFeatureProvider(dictionary:["picture":input])
    var byte:UInt8 = 0
    while read(0,&byte,1) == 1, byte == 80 {
        try autoreleasepool {
            guard let out = try model.prediction(from:features).featureValue(for:"result")?.multiArrayValue,
                  out.dataType == .float16, out.shape.map(\.intValue) == shape, out.strides.map(\.intValue)[3] == 1
            else { stop("Unexpected model output") }
            let s = out.strides.map(\.intValue)
            out.withUnsafeBytes { p in
                for c in 0..<shape[1] { for y in 0..<shape[2] {
                    memcpy(memory+(c*shape[2]+y)*shape[3]*2,p.baseAddress!+(c*s[1]+y*s[2])*2,shape[3]*2)
                } }
            }
        }
        var ok:UInt8 = 75
        guard write(1,&ok,1) == 1 else { break }
    }
} catch { stop("\(error)") }
